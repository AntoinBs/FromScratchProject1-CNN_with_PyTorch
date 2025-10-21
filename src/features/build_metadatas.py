import os

import pandas as pd

def build_metadata(data_dir: str) -> pd.DataFrame:
    """Build metadata dataframe from files in the specified directory."""

    print(f"Building metadata from directory: {data_dir}")

    df = {
        'file_name': [],
        'image_path': [],
        'mask_path': [],
        'label': []
    }

    for filename in os.listdir(data_dir): # iterate over files in the directory
        full_path = os.path.join(data_dir, filename)
        if os.path.isdir(full_path): # skip directories
            label = "_".join(filename.upper().split(" ")) # use directory name as label
            print(f"Find label: {label}")
            new_name = "/".join(full_path.split("/")[:-1] + [label]) # create new path with modified name
            os.rename(full_path, new_name) # rename directory to match expected pattern
            
            # iterate over images in the directory
            for image_file in os.listdir(os.path.join(new_name, "images")):
                file_name = image_file.split(".")[0] # get file name without extension
                file_number = file_name.split("-")[-1] # get file number
                file_name = f"{label}-{file_number}" # create new file name with label
                image_path = os.path.join(new_name, "images", file_name + ".png")
                mask_path = os.path.join(new_name, "masks", file_name + ".png")
                os.rename(os.path.join(new_name, "images", image_file), image_path) # rename image file
                os.rename(os.path.join(new_name, "masks", image_file), mask_path) # rename correspondant mask file

                # append data to dataframe
                df["file_name"].append(file_name)
                df["image_path"].append(image_path)
                df["mask_path"].append(mask_path)
                df["label"].append(label)

    metadata = pd.DataFrame(df) # create dataframe from collected data

    return metadata

if __name__ == "__main__":

    data_dir = "data/raw"
    metadata_df = build_metadata(data_dir) # create metadata dataframe
    
    metadata_df.to_csv("data/raw/metadata.csv", index=False) # save to CSV

    print("Metadata CSV saved to data/raw/metadata.csv")