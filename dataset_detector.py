import os
import sys

# Supported extensions
SUPPORTED_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp')

def is_hidden_or_system(path, name):
    """
    Check if a file or directory is hidden or a system file.
    Works by checking if it starts with '.' or has the hidden attribute on Windows.
    """
    if name.startswith('.'):
        return True
    
    # Ignore OS X metadata folders/files
    if name == '__MACOSX' or name == '__pycache__':
        return True

    # Windows specific hidden check
    if os.name == 'nt':
        try:
            import ctypes
            attrs = ctypes.windll.kernel32.GetFileAttributesW(path)
            assert attrs != -1
            return bool(attrs & 2)  # FILE_ATTRIBUTE_HIDDEN is 2
        except Exception:
            pass
            
    return False

def find_dataset_candidates(project_root):
    """
    Recursively search for dataset folders starting from the project_root.
    Returns a list of dictionaries containing resolved absolute paths and relative paths.
    """
    candidates = []
    
    # Normalized synonym definitions
    split_synonyms = {
        'train': {'train'},
        'validation': {'val', 'valid', 'validation'},
        'test': {'test', 'testing', 'test_data'}
    }
    
    class_synonyms = {
        'normal': {'normal'},
        'pneumonia': {'pneumonia'}
    }

    # Walk directories
    for root, dirs, files in os.walk(project_root):
        # Filter out hidden or system directories to avoid deep scans of irrelevant folders (.git, .venv, etc)
        dirs[:] = [d for d in dirs if not is_hidden_or_system(os.path.join(root, d), d)]
        
        # Check current root's subdirectories
        subdirs_map = {}
        for d in dirs:
            subdirs_map[d.lower()] = d
            
        # Match splits
        matched_splits = {}
        for split_key, synonyms in split_synonyms.items():
            for syn in synonyms:
                if syn in subdirs_map:
                    matched_splits[split_key] = os.path.join(root, subdirs_map[syn])
                    break
        
        # We need all three splits to be present at the current level
        if len(matched_splits) == 3:
            # Now verify if each split has the class subfolders
            structure_valid = True
            resolved_splits = {}
            
            for split_key, split_path in matched_splits.items():
                try:
                    split_subdirs = [d for d in os.listdir(split_path) 
                                     if os.path.isdir(os.path.join(split_path, d)) 
                                     and not is_hidden_or_system(os.path.join(split_path, d), d)]
                except OSError:
                    structure_valid = False
                    break
                    
                split_subdirs_map = {d.lower(): d for d in split_subdirs}
                
                matched_classes = {}
                for class_key, synonyms in class_synonyms.items():
                    for syn in synonyms:
                        if syn in split_subdirs_map:
                            matched_classes[class_key] = os.path.join(split_path, split_subdirs_map[syn])
                            break
                            
                if len(matched_classes) == 2:
                    resolved_splits[split_key] = {
                        'root': split_path,
                        'normal': matched_classes['normal'],
                        'pneumonia': matched_classes['pneumonia']
                    }
                else:
                    structure_valid = False
                    break
            
            if structure_valid:
                candidates.append({
                    'dataset_root': root,
                    'splits': resolved_splits
                })
                
    return candidates

def get_image_count(dir_path):
    """
    Counts images of supported types in a directory, ignoring hidden files.
    """
    if not os.path.isdir(dir_path):
        return 0
    count = 0
    try:
        for entry in os.scandir(dir_path):
            if entry.is_file() and not is_hidden_or_system(entry.path, entry.name):
                ext = os.path.splitext(entry.name.lower())[1]
                if ext in SUPPORTED_EXTENSIONS:
                    count += 1
    except OSError:
        pass
    return count

def detect_dataset(project_root=None):
    """
    Detect the dataset, verify its structure, count images, and print summary.
    Raises ValueError if no valid dataset structure is found.
    Returns a dictionary of paths and metadata relative to the project root.
    """
    if project_root is None:
        # Default to the directory where this script is located
        project_root = os.path.dirname(os.path.abspath(__file__))
        
    candidates = find_dataset_candidates(project_root)
    
    if not candidates:
        raise ValueError(
            f"Dataset structure verification failed.\n"
            f"Could not find a valid dataset folder under: '{project_root}'\n"
            f"Expected structure:\n"
            f"  dataset_root/\n"
            f"    ├── train/ (with NORMAL/ and PNEUMONIA/ class folders)\n"
            f"    ├── val/ or valid/ or validation/ (with NORMAL/ and PNEUMONIA/ class folders)\n"
            f"    └── test/ or testing/ or test_data/ (with NORMAL/ and PNEUMONIA/ class folders)\n"
        )
        
    # Sort candidates by depth of the dataset root relative to the project root (shallowest first)
    candidates.sort(key=lambda c: len(os.path.relpath(c['dataset_root'], project_root).split(os.sep)))
    
    selected = candidates[0]
    dataset_root = selected['dataset_root']
    splits = selected['splits']
    
    # Calculate relative paths and count images
    result = {
        'project_root': project_root,
        'dataset_root': os.path.relpath(dataset_root, project_root),
        'splits': {}
    }
    
    for split_key, paths in splits.items():
        normal_cnt = get_image_count(paths['normal'])
        pneumonia_cnt = get_image_count(paths['pneumonia'])
        
        result['splits'][split_key] = {
            'root': os.path.relpath(paths['root'], project_root),
            'normal': os.path.relpath(paths['normal'], project_root),
            'pneumonia': os.path.relpath(paths['pneumonia'], project_root),
            'normal_count': normal_cnt,
            'pneumonia_count': pneumonia_cnt,
            'total_count': normal_cnt + pneumonia_cnt
        }
        
    return result

def print_summary(metadata):
    """
    Prints a clean, formatted summary of the dataset.
    """
    dataset_root_rel = metadata['dataset_root']
    print("=" * 60)
    print("                 DATASET AUTO-DETECTION SUMMARY                 ")
    print("=" * 60)
    print(f"Detected Dataset Root (Relative): {dataset_root_rel}")
    print("-" * 60)
    print(f"{'Split':<15} | {'NORMAL (class)':<15} | {'PNEUMONIA (class)':<15} | {'Total':<10}")
    print("-" * 60)
    
    grand_total = 0
    for split_name in ['train', 'validation', 'test']:
        split_info = metadata['splits'].get(split_name, {})
        normal = split_info.get('normal_count', 0)
        pneumonia = split_info.get('pneumonia_count', 0)
        tot = split_info.get('total_count', 0)
        grand_total += tot
        print(f"{split_name.capitalize():<15} | {normal:<15} | {pneumonia:<15} | {tot:<10}")
        
    print("-" * 60)
    print(f"{'GRAND TOTAL':<37} | {grand_total:<10}")
    print("=" * 60)

if __name__ == '__main__':
    try:
        meta = detect_dataset()
        print_summary(meta)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
