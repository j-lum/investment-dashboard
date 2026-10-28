import os
import sys

if sys.stdout.encoding.lower() != 'utf-8':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from data_collector import fetch_data, save_data
from synthetic_generator import generate_synthetic_levered, stitch_real_and_synthetic

def main():
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
    
    print("--- QQQ (1x) and TQQQ (3x NASDAQ-100) using defeatbeta-api ---")
    qqq_data = fetch_data("QQQ", start_date="1999-03-10")
    if len(qqq_data) > 0:
        save_data(qqq_data, "QQQ", data_dir)
        print("\nGenerating synthetic TQQQ from QQQ...")
        synthetic_tqqq = generate_synthetic_levered(qqq_data, leverage=3.0)
        
        tqqq_data = fetch_data("TQQQ", start_date="1999-03-10")
        if len(tqqq_data) > 0:
            save_data(tqqq_data, "TQQQ", data_dir)
            stitched_tqqq = stitch_real_and_synthetic(synthetic_tqqq, tqqq_data)
        else:
            print("Note: TQQQ actual data missing in defeatbeta-api. Using pure synthetic data.")
            stitched_tqqq = synthetic_tqqq.copy()
            stitched_tqqq['Price'] = stitched_tqqq['Synthetic_Price']
            stitched_tqqq['Is_Synthetic'] = True
            
        out_path = os.path.join(data_dir, "TQQQ_Extended_History.csv")
        stitched_tqqq.to_csv(out_path)
        print(f"Saved extended history for TQQQ to {out_path}")
    else:
        print("Failed to fetch underlying QQQ data.")

if __name__ == "__main__":
    main()
