import pandas as pd
import os

# Define your files and their labels
files_to_combine = {
    'Clear_Signal_Metrix_Evaluation.csv': 0,
    'ST_Signal_Metrix_Evaluation.csv': 1,
    'GS_Signal_Metrix_Evaluation.csv': 2,
    'SW_Signal_Metrix_Evaluation.csv': 3
}

master_list = []

for filename, label_value in files_to_combine.items():
    if os.path.exists(filename):
        df = pd.read_csv(filename)
        
        # Add the label (0, 1, 2, or 3)
        df['Label'] = label_value
        
        master_list.append(df)
        print(f"Successfully added {filename}")
    else:
        print(f"File not found: {filename}")

if master_list:
    # Stack all 4 files on top of each other
    final_data = pd.concat(master_list, ignore_index=True)
    
    # CORRECTED PATH: The quotes now cover the whole path
    output_path = '/home/zainab/my_project/ML/Master_Evaluation_Data.csv'
    final_data.to_csv(output_path, index=False)
    print(f"\n'{output_path}' created successfully!")