from datasets import load_dataset
for d in ['ngocuong/Deepfake', 'Banananafish/Deepfake-Detection', 'Deepfake-Media/Deepfake-Faces']:
    try:
        dt = load_dataset(d, split='train[:1]')
        print(d, dt.column_names)
        break
    except Exception as e:
        pass
