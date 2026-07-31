#!/bin/bash

# Install Python requirements
pip install -r requirements.txt

# Install Vulkan library and tools
sudo apt-get update
sudo apt-get install -y libvulkan1 vulkan-tools

# Check if vulkaninfo runs successfully
if vulkaninfo > /dev/null 2>&1; then
    echo "Vulkan is configured correctly."
else
    echo "Vulkaninfo failed. Checking Nvidia ICD configuration..."
    
    ICD_PATH="/usr/share/vulkan/icd.d/nvidia_icd.json"
    
    # Check if the Nvidia ICD file exists
    if [ ! -f "$ICD_PATH" ]; then
        echo "Nvidia ICD file not found. Creating $ICD_PATH..."
        
        # Ensure the directory exists
        sudo mkdir -p /usr/share/vulkan/icd.d/
        
        # Write the JSON content to the file
        sudo tee "$ICD_PATH" > /dev/null << 'EOF'
{
    "file_format_version" : "1.0.0",
    "ICD": {
        "library_path": "libGLX_nvidia.so.0",
        "api_version" : "1.2.155"
    }
}
EOF
        echo "ICD file created successfully. Please rerun vulkaninfo to test."
    else
        echo "Nvidia ICD file already exists at $ICD_PATH but vulkaninfo still failed."
        echo "You may need to verify your Nvidia proprietary driver installation."
    fi
fi
