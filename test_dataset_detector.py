import os
import unittest
import tempfile
import shutil
from dataset_detector import detect_dataset, find_dataset_candidates

class TestDatasetDetector(unittest.TestCase):
    def setUp(self):
        # Create a temporary directory for our mock projects
        self.test_dir = tempfile.mkdtemp()

    def tearDown(self):
        # Clean up temporary directory after each test
        shutil.rmtree(self.test_dir)

    def create_mock_structure(self, base_path, structure):
        """
        Recursively creates directory structure and dummy files.
        structure: dict where keys are folder/file names and values are dicts (subfolders) or string/bytes (files)
        """
        for name, contents in structure.items():
            path = os.path.join(base_path, name)
            if isinstance(contents, dict):
                os.makedirs(path, exist_ok=True)
                self.create_mock_structure(path, contents)
            else:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, 'w') as f:
                    f.write(contents)

    def test_valid_detection_standard(self):
        # Standard chest_xray structure: train, val, test splits with NORMAL and PNEUMONIA class folders
        structure = {
            'my_dataset': {
                'train': {
                    'NORMAL': {'img1.jpg': '', 'img2.png': '', '.DS_Store': ''},
                    'PNEUMONIA': {'img3.jpeg': '', 'img4.bmp': '', 'ignored.txt': ''}
                },
                'val': {
                    'NORMAL': {'img5.jpg': ''},
                    'PNEUMONIA': {'img6.png': ''}
                },
                'test': {
                    'NORMAL': {'img7.bmp': ''},
                    'PNEUMONIA': {'img8.jpg': ''}
                }
            }
        }
        self.create_mock_structure(self.test_dir, structure)
        
        # Run detection
        metadata = detect_dataset(self.test_dir)
        
        # Check detected path (relative from project_root which is self.test_dir in this test)
        self.assertEqual(metadata['dataset_root'], 'my_dataset')
        
        # Verify splits exist in metadata
        self.assertIn('train', metadata['splits'])
        self.assertIn('validation', metadata['splits'])
        self.assertIn('test', metadata['splits'])
        
        # Verify counts (hidden and unsupported formats ignored)
        # Train normal: img1.jpg, img2.png = 2 (dotfile .DS_Store ignored)
        # Train pneumonia: img3.jpeg, img4.bmp = 2 (ignored.txt ignored)
        self.assertEqual(metadata['splits']['train']['normal_count'], 2)
        self.assertEqual(metadata['splits']['train']['pneumonia_count'], 2)
        self.assertEqual(metadata['splits']['train']['total_count'], 4)
        
        # Val counts: 1 each
        self.assertEqual(metadata['splits']['validation']['normal_count'], 1)
        self.assertEqual(metadata['splits']['validation']['pneumonia_count'], 1)
        
        # Test counts: 1 each
        self.assertEqual(metadata['splits']['test']['normal_count'], 1)
        self.assertEqual(metadata['splits']['test']['pneumonia_count'], 1)

    def test_case_insensitivity_and_synonyms(self):
        # Folder names with unusual casing and synonyms
        structure = {
            'custom_data_folder': {
                'tRaIn': {
                    'normal': {'img1.JPG': ''},
                    'PnEuMoNiA': {'img2.png': ''}
                },
                'validation': { # synonym for val
                    'Normal': {'img3.PNG': ''},
                    'pneumonia': {'img4.jpg': ''}
                },
                'test_data': { # synonym for test
                    'NORMAL': {'img5.jpeg': ''},
                    'Pneumonia': {'img6.bmp': ''}
                }
            }
        }
        self.create_mock_structure(self.test_dir, structure)
        
        metadata = detect_dataset(self.test_dir)
        
        self.assertEqual(metadata['dataset_root'], 'custom_data_folder')
        self.assertEqual(metadata['splits']['train']['normal_count'], 1)
        self.assertEqual(metadata['splits']['validation']['pneumonia_count'], 1)
        self.assertEqual(metadata['splits']['test']['total_count'], 2)

    def test_missing_split_raises_error(self):
        # Missing validation/val split
        structure = {
            'my_dataset': {
                'train': {
                    'NORMAL': {'img1.jpg': ''},
                    'PNEUMONIA': {'img2.jpg': ''}
                },
                'test': {
                    'NORMAL': {'img3.jpg': ''},
                    'PNEUMONIA': {'img4.jpg': ''}
                }
            }
        }
        self.create_mock_structure(self.test_dir, structure)
        
        with self.assertRaises(ValueError) as context:
            detect_dataset(self.test_dir)
            
        self.assertIn("Dataset structure verification failed", str(context.exception))

    def test_missing_class_raises_error(self):
        # Missing NORMAL folder in val
        structure = {
            'my_dataset': {
                'train': {
                    'NORMAL': {'img1.jpg': ''},
                    'PNEUMONIA': {'img2.jpg': ''}
                },
                'val': {
                    # Missing NORMAL!
                    'PNEUMONIA': {'img3.jpg': ''}
                },
                'test': {
                    'NORMAL': {'img4.jpg': ''},
                    'PNEUMONIA': {'img5.jpg': ''}
                }
            }
        }
        self.create_mock_structure(self.test_dir, structure)
        
        with self.assertRaises(ValueError) as context:
            detect_dataset(self.test_dir)
            
        self.assertIn("Dataset structure verification failed", str(context.exception))

    def test_depth_sorting(self):
        # Create nested folders that both qualify as candidates.
        # e.g., self.test_dir/shallow_dataset/
        # and self.test_dir/shallow_dataset/nested/deep_dataset/
        structure = {
            'shallow_dataset': {
                'train': {
                    'NORMAL': {'img1.jpg': ''},
                    'PNEUMONIA': {'img2.jpg': ''}
                },
                'val': {
                    'NORMAL': {'img3.jpg': ''},
                    'PNEUMONIA': {'img4.jpg': ''}
                },
                'test': {
                    'NORMAL': {'img5.jpg': ''},
                    'PNEUMONIA': {'img6.jpg': ''}
                },
                'nested': {
                    'deep_dataset': {
                        'train': {
                            'NORMAL': {'imgA.jpg': '', 'imgB.jpg': ''},
                            'PNEUMONIA': {'imgC.jpg': ''}
                        },
                        'val': {
                            'NORMAL': {'imgD.jpg': ''},
                            'PNEUMONIA': {'imgE.jpg': ''}
                        },
                        'test': {
                            'NORMAL': {'imgF.jpg': ''},
                            'PNEUMONIA': {'imgG.jpg': ''}
                        }
                    }
                }
            }
        }
        self.create_mock_structure(self.test_dir, structure)
        
        # It should prioritize the shallow_dataset because it has a smaller path depth (depth 1 vs 3)
        metadata = detect_dataset(self.test_dir)
        self.assertEqual(metadata['dataset_root'], 'shallow_dataset')
        self.assertEqual(metadata['splits']['train']['normal_count'], 1)

if __name__ == '__main__':
    unittest.main()
