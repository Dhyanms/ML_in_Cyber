"""
ARFF File Fixer
Fixes common ARFF formatting issues like extra spaces in attribute definitions
"""

import os
import re

def fix_arff_file(input_path, output_path=None):
    """
    Fix ARFF file formatting issues
    
    Common issues fixed:
    - Extra spaces in attribute definitions: " 'icmp'" → 'icmp'
    - Inconsistent spacing around commas
    - UTF-8 encoding issues
    """
    
    if output_path is None:
        output_path = input_path
    
    print(f"Reading: {input_path}")
    
    try:
        # Read the file
        with open(input_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Fix 1: Remove extra spaces in attribute definitions
        # Pattern: {'tcp','udp', " 'icmp'"} → {'tcp','udp','icmp'}
        print("  Fixing attribute definitions...")
        
        # Remove spaces before quoted values
        content = re.sub(r',\s+(["\'])', r',\1', content)
        
        # Remove spaces after opening brace
        content = re.sub(r'\{\s+', '{', content)
        
        # Remove spaces before closing brace
        content = re.sub(r'\s+\}', '}', content)
        
        # Remove spaces after commas in attribute definitions
        content = re.sub(r',\s+(["\'])', r',\1', content)
        
        # Fix 2: Fix the specific icmp issue
        # Pattern: " 'icmp'" → 'icmp'
        content = content.replace("\" 'icmp'\"", "'icmp'")
        content = content.replace("' 'icmp'", "'icmp'")
        content = content.replace(" 'icmp'", "'icmp'")
        
        # Write the fixed file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f"✓ Fixed: {output_path}")
        return True
        
    except Exception as e:
        print(f"✗ Error: {str(e)}")
        return False

def fix_all_arff_files(folder="ids_dataset"):
    """Fix all ARFF files in a folder"""
    
    if not os.path.exists(folder):
        print(f"✗ Folder not found: {folder}")
        return False
    
    print(f"Scanning folder: {folder}")
    arff_files = [f for f in os.listdir(folder) if f.endswith('.arff')]
    
    if not arff_files:
        print("✗ No ARFF files found")
        return False
    
    print(f"Found {len(arff_files)} ARFF files")
    
    success_count = 0
    for filename in arff_files:
        filepath = os.path.join(folder, filename)
        print(f"\nProcessing: {filename}")
        
        if fix_arff_file(filepath):
            success_count += 1
    
    print(f"\n{'='*60}")
    print(f"✓ Fixed {success_count}/{len(arff_files)} files")
    print(f"{'='*60}")
    
    return success_count == len(arff_files)

if __name__ == "__main__":
    print("="*60)
    print("ARFF File Fixer")
    print("="*60)
    
    # Fix all ARFF files in ids_dataset folder
    success = fix_all_arff_files("ids_dataset")
    
    if success:
        print("\n✓ All files fixed! Now run: python run_ids_analysis.py")
    else:
        print("\n⚠ Some files may have issues. Check the output above.")