import numpy as np
from escnn.group import Representation

def create_permutation_rep(G, perm_indices, name):
    """
    Creates an escnn representation for a permutation under a Reflection/C2 group.
    
    Args:
        G: escnn symmetry group (e.g., escnn.group.O1() or escnn.group.cyclic_group(2))
        perm_indices: A list where index 'i' maps to 'perm_indices[i]' when mirrored.
        name: A string name for the representation.
    """
    irreps = []
    size = len(perm_indices)
    Q = np.zeros((size, size)) # Change of basis matrix
    
    visited = set()
    col = 0
    
    # Identify the specific irrep ID for a sign-flip
    flip_irrep_id = G.irrep(1).id 
    trivial_irrep_id = G.trivial_representation.id
    
    for i in range(size):
        if i in visited:
            continue
            
        j = perm_indices[i]
        if i == j:
            # Fixed point (e.g., a scandot exactly on the centerline)
            irreps.append(trivial_irrep_id)
            Q[i, col] = 1.0
            col += 1
            visited.add(i)
        else:
            # Swapping pair (e.g., Left leg <-> Right leg)
            irreps.append(trivial_irrep_id)
            Q[i, col] = 1.0 / np.sqrt(2)
            Q[j, col] = 1.0 / np.sqrt(2)
            col += 1
            
            # Add sign-flip part
            irreps.append(flip_irrep_id)
            Q[i, col] = 1.0 / np.sqrt(2)
            Q[j, col] = -1.0 / np.sqrt(2)
            col += 1
            
            visited.add(i)
            visited.add(j)
            
    return Representation(G, name, irreps, Q)

def get_my_scandot_mirrors(Nx, Ny):
    """
    Generates the permutation list for a height scanner with 'xy' ordering.
    Nx: Number of points along the X axis (forward/backward)
    Ny: Number of points along the Y axis (left/right)
    """
    swap_indices = []
    
    for y in range(Ny):
        # Find the mirrored Y index (e.g., in an 11-wide grid, row 0 swaps with row 10)
        mirrored_y = (Ny - 1) - y
        
        for x in range(Nx):
            # The X index remains the same, but we pull from the mirrored Y row
            mirrored_flat_index = (mirrored_y * Nx) + x
            swap_indices.append(mirrored_flat_index)
            
    return swap_indices