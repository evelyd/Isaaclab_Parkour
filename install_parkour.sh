#!/bin/bash

# ==============================================================================
# CLEAN SETUP SCRIPT FOR ISAACLAB PARKOUR
# ==============================================================================

# 1. Configuration - EDIT THESE PATHS
export ISAACLAB_DIR="/home/edelia-iit.local/git/IsaacLab" # Change to your actual path
export ENV_NAME="parkour"

echo "[INFO] Starting clean setup for environment: $ENV_NAME"

# 2. Create and Activate Conda Environment
# IsaacLab usually requires Python 3.10 or 3.11
conda create -n $ENV_NAME python=3.11 -y
source $(conda info --base)/etc/profile.d/conda.sh
conda activate $ENV_NAME

echo "[INFO] Installing isaacsim..."

pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com

echo "[INFO] Environment created. Installing IsaacLab core dependencies..."

# 3. Install IsaacLab Core
# This ensures the base 'isaaclab' module is registered
cd $ISAACLAB_DIR
./isaaclab.sh --install # or "./isaaclab.sh -i"

# 4. Clone/Navigate to Parkour Repo
# The authors suggest placing it inside IsaacLab
cd $ISAACLAB_DIR
if [ ! -d "Isaaclab_Parkour" ]; then
    git clone https://github.com/CAI23sbP/Isaaclab_Parkour.git
fi
cd Isaaclab_Parkour

# 5. Install missing build dependencies
# We install 'toml' globally in the env so '--no-build-isolation' works
pip install toml

# 6. Install Parkour Packages
echo "[INFO] Installing Parkour packages..."
# Install the main package
pip install -e . --no-build-isolation
# Install the tasks sub-package
cd parkour_tasks
pip install -e . --no-build-isolation
cd ..

# 7. AUTOMATED FIX: The 'dump_pickle' Deprecation
# We use 'sed' to remove the problematic import and inject a replacement function
# targeting scripts/rsl_rl/train.py (the primary entry point)

echo "[INFO] Applying monkey-patch for dump_pickle..."

TARGET_SCRIPT="scripts/rsl_rl/train.py"

if [ -f "$TARGET_SCRIPT" ]; then
    # Remove the import from isaaclab.utils.io
    sed -i "s/from isaaclab.utils.io import dump_yaml, dump_pickle/from isaaclab.utils.io import dump_yaml/" "$TARGET_SCRIPT"
    
    # Inject the replacement function after the imports
    sed -i "15i import os\nimport pickle\ndef dump_pickle(filename, data):\n    os.makedirs(os.path.dirname(filename), exist_ok=True)\n    with open(filename, 'wb') as f: pickle.dump(data, f)\n" "$TARGET_SCRIPT"
    echo "[SUCCESS] Patched $TARGET_SCRIPT"
else
    echo "[WARN] Could not find $TARGET_SCRIPT to patch."
fi

# 8. Final Verification
echo "------------------------------------------------"
echo "[DONE] Setup Complete."
echo "To verify, run:"
echo "conda activate $ENV_NAME"
echo "pip list | grep parkour"
echo "------------------------------------------------"