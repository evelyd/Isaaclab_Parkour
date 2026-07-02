from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn
from torch.distributions import Normal

import escnn
from escnn.nn import FieldType, EquivariantModule, GeometricTensor
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra
from morpho_symm.utils.robot_utils import load_symmetric_system
from morpho_symm.nn.test_EMLP import get_kinematic_three_rep_two, get_ground_reaction_forces_rep_two, get_friction_rep
from .symmetry_utils import create_permutation_rep, get_my_scandot_mirrors

class ActorCriticSymmRMA(nn.Module):
    is_recurrent = False

    def __init__(
        self,
        num_critic_obs,
        num_actions,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="elu",
        init_noise_std=1.0,
        noise_std_type: str = "scalar",
        **kwargs,
    ):
        super(ActorCriticSymmRMA, self).__init__()

        # Define robot symmetries
        global G
        GlobalHydra.instance().clear()
        initialize(config_path="../../../MorphoSymm/morpho_symm/cfg/robot", version_base='1.3')
        robot_name = 'a1'
        robot_cfg = compose(config_name=f"{robot_name}.yaml")
        robot, G = load_symmetric_system(robot_cfg=robot_cfg)
        self.G = G
        gspace = escnn.gspaces.no_base_space(G)

        # Define the group representations
        rep_QJ = G.representations["Q_js"]  
        rep_TqQJ = G.representations["TqQ_js"]  
        rep_O3 = G.representations["Rd"]  
        rep_O3_pseudo = G.representations["Rd_pseudo"]  
        trivial_rep = G.trivial_representation
        rep_kin_three = get_kinematic_three_rep_two(G)
        rep_friction = get_friction_rep(G, rep_kin_three)
        rep_flip = G.irrep(1)

        rep_QJ_perm = create_permutation_rep(G, robot_cfg.permutation_Q_js[0], "QJ_perm")

        scandot_swap_indices = get_my_scandot_mirrors(12, 11) 
        rep_scandot = create_permutation_rep(G, scandot_swap_indices, "scandots_perm")

        contact_swap_indices = [1, 0, 3, 2] 
        rep_contact = create_permutation_rep(G, contact_swap_indices, "contact_perm")

        rep_obs_buf_list = (
            [rep_O3_pseudo] + [rep_O3_pseudo] + [rep_flip] + [rep_flip] + 
            [trivial_rep] + [rep_flip] + [trivial_rep] + [trivial_rep] + 
            [trivial_rep] + [rep_QJ] + [rep_TqQJ] + [rep_TqQJ] + [rep_contact]
        )
        rep_priv_explicit_list = [rep_O3, rep_O3, rep_O3]
        rep_priv_latent_list = (
            [trivial_rep] + [rep_O3] + [trivial_rep] + [rep_QJ_perm] + [rep_QJ_perm]
        )
        
        state_transition_list = rep_obs_buf_list + [rep_scandot] + rep_priv_explicit_list + rep_priv_latent_list
        base_transition_list = rep_obs_buf_list * 10 
        in_field_transition_list = state_transition_list + base_transition_list

        self.gspace = gspace
        self.state_type = FieldType(gspace, state_transition_list)
        self.in_field_type = FieldType(gspace, in_field_transition_list)
        self.out_field_type = FieldType(gspace, [rep_QJ])
        self.critic_in_field_type = self.in_field_type
        critic_out_field_type = FieldType(gspace, [G.trivial_representation])

        # Create the equivariant actor and invariant critic
        actor_cfg = kwargs.get('actor', {})
        
        self.actor = EquivariantActor(
            gspace=gspace,
            num_prop=actor_cfg.get('num_prop', 53),
            num_scan=actor_cfg.get('num_scan', 12),
            num_priv_explicit=actor_cfg.get('num_priv_explicit', 9),
            num_priv_latent=actor_cfg.get('num_priv_latent', 29),
            num_hist=actor_cfg.get('num_hist', 10),
            
            prop_type=FieldType(gspace, rep_obs_buf_list),
            scan_type=FieldType(gspace, [rep_scandot]),
            priv_explicit_type=FieldType(gspace, rep_priv_explicit_list),
            priv_latent_type=FieldType(gspace, rep_priv_latent_list), 
            hist_type=FieldType(gspace, base_transition_list),
            action_type=self.out_field_type,
            
            actor_hidden_dims=actor_hidden_dims,
            priv_encoder_dims=kwargs.get('priv_encoder_dims', [64, 20]),
            scan_encoder_dims=kwargs.get('scan_encoder_dims', [128, 64, 32]),
            activation=activation
        )

        self.critic = SimpleEMLP(
            self.critic_in_field_type, critic_out_field_type,
            hidden_dims=critic_hidden_dims,
            activation=activation
        )

        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        self.distribution = None
        Normal.set_default_validate_args = False

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev
    
    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observations, hist_encoding=False):
        mean = self.actor(observations, hist_encoding=hist_encoding)
        
        if self.noise_std_type == "scalar":
            std = mean * 0. + self.std
        elif self.noise_std_type == "log":
            std = torch.exp(self.log_std).expand_as(mean)
        else:
            raise ValueError(f"Unknown std type: {self.noise_std_type}")
            
        self.distribution = Normal(mean, std)

    def act(self, observations, hist_encoding=False, **kwargs):
        self.update_distribution(observations, hist_encoding)
        return self.distribution.sample()
    
    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)
    
    def act_inference(self, observations, hist_encoding=False, scandots_latent=None, **kwargs):
        actions_mean = self.actor(observations, hist_encoding=hist_encoding, scandots_latent=scandots_latent)
        return actions_mean

    def evaluate(self, critic_observations, **kwargs):
        critic_obs_geo = GeometricTensor(critic_observations, self.critic_in_field_type)
        value = self.critic(critic_obs_geo).tensor
        return value

    def load_state_dict(self, state_dict, strict=False):
        # Force strict=False to ignore escnn's computed matrix buffers
        super().load_state_dict(state_dict, strict=False)
        return True

    def reset(self, dones=None):
        pass

class EquivariantActor(nn.Module):
    def __init__(
        self,
        gspace,
        num_prop, num_scan, num_priv_explicit, num_priv_latent, num_hist,
        prop_type, scan_type, priv_explicit_type, priv_latent_type, hist_type, action_type,
        actor_hidden_dims, priv_encoder_dims, scan_encoder_dims, activation
    ):
        super().__init__()

        self.num_prop = num_prop
        self.num_scan = num_scan
        self.num_priv_explicit = num_priv_explicit
        self.num_priv_latent = num_priv_latent
        self.num_hist = num_hist

        self.prop_type = prop_type
        self.scan_type = scan_type
        self.priv_explicit_type = priv_explicit_type
        self.priv_latent_type = priv_latent_type
        self.hist_type = hist_type

        group = gspace.fibergroup
        
        def make_latent_type(target_dim):
            num_reps = max(1, target_dim // group.order())
            return FieldType(gspace, [group.regular_representation] * num_reps)

        self.scan_latent_out_type = make_latent_type(scan_encoder_dims[-1])
        self.priv_latent_out_type = make_latent_type(priv_encoder_dims[-1])
        
        self.scan_encoder = SimpleEMLP(self.scan_type, self.scan_latent_out_type, hidden_dims=scan_encoder_dims[:-1], activation=activation)
        self.priv_encoder = SimpleEMLP(self.priv_latent_type, self.priv_latent_out_type, hidden_dims=priv_encoder_dims[:-1], activation=activation)
        
        self.history_encoder = SimpleEMLP(self.hist_type, self.priv_latent_out_type, hidden_dims=[256, 128], activation=activation)

        self.backbone_in_type = self.prop_type + self.scan_latent_out_type + self.priv_explicit_type + self.priv_latent_out_type
        self.actor_backbone = SimpleEMLP(self.backbone_in_type, action_type, hidden_dims=actor_hidden_dims, activation=activation)

    def infer_priv_latent(self, obs):
        start = self.num_prop + self.num_scan + self.num_priv_explicit
        end = start + self.num_priv_latent
        priv_tensor = obs[:, start:end]
        priv_geo = GeometricTensor(priv_tensor, self.priv_latent_type)
        return self.priv_encoder(priv_geo).tensor

    def infer_hist_latent(self, obs):
        hist_tensor = obs[:, -self.num_hist * self.num_prop:]
        hist_geo = GeometricTensor(hist_tensor, self.hist_type)
        return self.history_encoder(hist_geo).tensor

    def forward(self, obs, hist_encoding: bool, scandots_latent=None):
        prop_tensor = obs[:, :self.num_prop]
        priv_exp_start = self.num_prop + self.num_scan
        priv_exp_tensor = obs[:, priv_exp_start : priv_exp_start + self.num_priv_explicit]

        if scandots_latent is None:
            scan_tensor = obs[:, self.num_prop : self.num_prop + self.num_scan]
            scan_geo = GeometricTensor(scan_tensor, self.scan_type)
            scan_latent_tensor = self.scan_encoder(scan_geo).tensor
        else:
            scan_latent_tensor = scandots_latent if isinstance(scandots_latent, torch.Tensor) else scandots_latent.tensor

        if hist_encoding:
            latent_tensor = self.infer_hist_latent(obs)
        else:
            latent_tensor = self.infer_priv_latent(obs)

        backbone_input_tensor = torch.cat([prop_tensor, scan_latent_tensor, priv_exp_tensor, latent_tensor], dim=1)
        backbone_input_geo = GeometricTensor(backbone_input_tensor, self.backbone_in_type)
        
        # Forward pass
        return self.actor_backbone(backbone_input_geo).tensor

class SimpleEMLP(EquivariantModule):
    def __init__(self,
                 in_type: FieldType,
                 out_type: FieldType,
                 hidden_dims = [256, 256, 256],
                 bias: bool = True,
                 actor: bool = True,
                 activation: str = "ReLU"):
        super().__init__()
        self.out_type = out_type
        gspace = in_type.gspace
        group = gspace.fibergroup

        layer_in_type = in_type
        self.net = escnn.nn.SequentialModule()
        for n in range(len(hidden_dims)):
            layer_out_type = FieldType(gspace, [group.regular_representation] * int((hidden_dims[n] / group.order())))

            self.net.add_module(f"linear_{n}: in={layer_in_type.size}-out={layer_out_type.size}",
                             escnn.nn.Linear(layer_in_type, layer_out_type, bias=bias))
            self.net.add_module(f"act_{n}", self.get_activation(activation, layer_out_type))

            layer_in_type = layer_out_type

        if actor:
            self.net.add_module(f"linear_{len(hidden_dims)}: in={layer_in_type.size}-out={out_type.size}",
                                escnn.nn.Linear(layer_in_type, out_type, bias=bias))
            self.extra_layer = None
        else:
            num_inv_features = len(layer_in_type.irreps)
            self.extra_layer = torch.nn.Linear(num_inv_features, out_type.size, bias=False)

    def forward(self, x: GeometricTensor) -> GeometricTensor:
        x= self.net(x)
        if self.extra_layer:
            x = self.extra_layer(x.tensor)
        return x

    @staticmethod
    def get_activation(activation: str, hidden_type: FieldType) -> EquivariantModule:
        if activation.lower() == "relu":
            return escnn.nn.ReLU(hidden_type)
        elif activation.lower() == "elu":
            return escnn.nn.ELU(hidden_type)
        elif activation.lower() == "lrelu":
            return escnn.nn.LeakyReLU(hidden_type)
        else:
            raise NotImplementedError

    def evaluate_output_shape(self, input_shape):
        """Returns the output shape of the model given an input shape."""
        batch_size = input_shape[0]
        return batch_size, self.out_type.size

    def export(self):
        """Exports the model to a torch.nn.Sequential instance."""
        sequential = nn.Sequential()
        for name, module in self.net.named_children():
            sequential.add_module(name, module.export())
        return sequential

class EquivariantDepthEncoder(nn.Module):
    def __init__(self, existing_gspace_0d, existing_prop_type, existing_latent_out_type, buffer_len=1):
        super().__init__()
        
        # --- 1. The 2D CNN (Vision) ---
        self.gspace_2d = escnn.gspaces.flip2dOnR2()
        
        # Depth images are scalar fields (1 channel per frame)
        self.img_in_type = FieldType(self.gspace_2d, [self.gspace_2d.trivial_repr] * buffer_len)
        
        c1, c2 = 16, 32  # CNN Channel dimensions
        type1 = FieldType(self.gspace_2d, [self.gspace_2d.regular_repr] * c1)
        type2 = FieldType(self.gspace_2d, [self.gspace_2d.regular_repr] * c2)
        
        # Equivariant CNN feature extractor
        self.features = escnn.nn.SequentialModule(
            escnn.nn.R2Conv(self.img_in_type, type1, kernel_size=5, stride=2, padding=2),
            escnn.nn.ReLU(type1),
            escnn.nn.PointwiseMaxPoolAntialiased(type1, kernel_size=2, stride=2),
            escnn.nn.R2Conv(type1, type2, kernel_size=3, stride=2, padding=1),
            escnn.nn.ReLU(type2)
        )

        # --- 2. The 0D MLP (Bridge) ---
        self.gspace_0d = existing_gspace_0d
        group = self.gspace_0d.fibergroup
        
        # The pooled CNN features map to 0D regular representations
        self.cnn_out_type_0d = FieldType(self.gspace_0d, [group.regular_representation] * c2)
        self.prop_type = existing_prop_type
        
        # Input to MLP: Pooled Vision + Proprioception
        self.mlp_in_type = self.cnn_out_type_0d + self.prop_type
        
        # Output of MLP: Latent (matches actor) + Yaw errors (sign flips)
        self.latent_out_type = existing_latent_out_type
        rep_flip = group.irrep(1)
        self.yaw_out_type = FieldType(self.gspace_0d, [rep_flip, rep_flip])
        
        self.final_out_type = self.latent_out_type + self.yaw_out_type
        
        # Final MLP
        self.mlp = SimpleEMLP(self.mlp_in_type, self.final_out_type, hidden_dims=[256, 128])

    def forward(self, depth_image, obs_prop):
        # 1. Ensure depth image has a channel dimension: [Batch, Channels, H, W]
        if depth_image.dim() == 3:
            depth_image = depth_image.unsqueeze(1)
            
        # 2. Process image through 2D CNN
        img_geo = GeometricTensor(depth_image, self.img_in_type)
        cnn_feat = self.features(img_geo)
        
        # 3. Global Average Pool (removes spatial H, W dimensions)
        pooled_tensor = cnn_feat.tensor.mean(dim=[-1, -2]) 
        
        # 4. Concatenate the raw PyTorch tensors directly
        mlp_in_tensor = torch.cat([pooled_tensor, obs_prop], dim=-1)
        
        # 5. Wrap the concatenated tensor in the combined 0D FieldType
        mlp_in_geo = GeometricTensor(mlp_in_tensor, self.mlp_in_type)
        
        # 6. Pass to MLP
        out_geo = self.mlp(mlp_in_geo)
        
        return out_geo.tensor

    def detach_hidden_states(self):
        # Prevents crashing in runner since we aren't using an RNN/GRU
        pass