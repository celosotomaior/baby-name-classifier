#!/usr/bin/env python3
"""
Download and prepare SSA baby names dataset for training.
Downloads the most popular names and creates balanced training files.
"""

import urllib.request
import zipfile
import os
from pathlib import Path
from collections import defaultdict

# SSA provides national baby names data
SSA_URL = "https://www.ssa.gov/oact/babynames/names.zip"

def download_ssa_data(output_dir="ssa_data"):
    """Download SSA baby names dataset."""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    zip_path = output_path / "names.zip"
    
    print(f"Downloading SSA baby names dataset from {SSA_URL}...")
    urllib.request.urlretrieve(SSA_URL, zip_path)
    print(f"✓ Downloaded to {zip_path}")
    
    print("Extracting ZIP file...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(output_path)
    print(f"✓ Extracted to {output_path}")
    
    return output_path

def parse_ssa_files(data_dir):
    """
    Parse SSA data files and aggregate name counts.
    
    Returns:
        (girl_names_dict, boy_names_dict) where keys are names and values are total counts
    """
    girl_counts = defaultdict(int)
    boy_counts = defaultdict(int)
    
    data_path = Path(data_dir)
    
    # Process all year files (yob*.txt format: Name,Gender,Count)
    year_files = sorted(data_path.glob("yob*.txt"))
    
    if not year_files:
        raise FileNotFoundError(f"No SSA data files found in {data_dir}")
    
    print(f"\nProcessing {len(year_files)} year files...")
    
    for year_file in year_files:
        year = year_file.stem.replace("yob", "")
        
        with open(year_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) == 3:
                    name, gender, count = parts
                    count = int(count)
                    
                    if gender == 'F':
                        girl_counts[name] += count
                    elif gender == 'M':
                        boy_counts[name] += count
    
    print(f"✓ Parsed {len(girl_counts)} unique girl names")
    print(f"✓ Parsed {len(boy_counts)} unique boy names")
    
    return girl_counts, boy_counts

def create_training_files(girl_counts, boy_counts, output_dir="../data", 
                          num_names=5000, min_occurrences=100):
    """
    Create balanced training files with top N most popular names.
    
    Args:
        girl_counts: Dict of girl names -> counts
        boy_counts: Dict of boy names -> counts
        output_dir: Where to save training files
        num_names: Number of names per gender to include
        min_occurrences: Minimum total occurrences to include a name
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Filter by minimum occurrences
    girl_counts = {name: count for name, count in girl_counts.items() 
                   if count >= min_occurrences}
    boy_counts = {name: count for name, count in boy_counts.items() 
                  if count >= min_occurrences}
    
    # Sort by count and take top N
    top_girls = sorted(girl_counts.items(), key=lambda x: x[1], reverse=True)[:num_names]
    top_boys = sorted(boy_counts.items(), key=lambda x: x[1], reverse=True)[:num_names]
    
    # Write to files
    girls_file = output_path / "girls.train"
    boys_file = output_path / "boys.train"
    
    with open(girls_file, 'w') as f:
        for name, count in top_girls:
            f.write(f"{name}\n")
    
    with open(boys_file, 'w') as f:
        for name, count in top_boys:
            f.write(f"{name}\n")
    
    print(f"\n✓ Created {girls_file} with {len(top_girls)} names")
    print(f"✓ Created {boys_file} with {len(top_boys)} names")
    
    # Print statistics
    print(f"\nGirl names statistics:")
    print(f"  Total occurrences: {sum(count for _, count in top_girls):,}")
    print(f"  Most common: {top_girls[0][0]} ({top_girls[0][1]:,} occurrences)")
    print(f"  Least common: {top_girls[-1][0]} ({top_girls[-1][1]:,} occurrences)")
    
    print(f"\nBoy names statistics:")
    print(f"  Total occurrences: {sum(count for _, count in top_boys):,}")
    print(f"  Most common: {top_boys[0][0]} ({top_boys[0][1]:,} occurrences)")
    print(f"  Least common: {top_boys[-1][0]} ({top_boys[-1][1]:,} occurrences)")

def main():
    print("=" * 80)
    print("SSA BABY NAMES DATASET PREPARATION")
    print("=" * 80)
    
    # Download data
    data_dir = download_ssa_data()
    
    # Parse all years
    girl_counts, boy_counts = parse_ssa_files(data_dir)
    
    # Create training files with 5000 names per gender
    create_training_files(girl_counts, boy_counts, num_names=5000, min_occurrences=100)
    
    print("\n" + "=" * 80)
    print("✅ DATASET PREPARATION COMPLETE")
    print("=" * 80)
    print("\nNext steps:")
    print("1. Restart the backend server to retrain with new data")
    print("2. Run accuracy test to verify improvements")

if __name__ == "__main__":
    main()
