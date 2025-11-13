import os
import xml.etree.ElementTree as ET

import pandas as pd
import torch
import torchvision.io as tv_io
from torch.utils.data import Dataset, DataLoader


def parse_xml_data(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    rows = []

    for track in root.findall("track"):
        track_id = int(track.get("id"))
        track_label = track.get("label")
        track_source = track.get("source")

        for box in track.findall("box"):
            row = {
                "track_id": track_id,
                "label": track_label,
                "source": track_source,
                "frame": int(box.get("frame")),
                "keyframe": int(box.get("keyframe")),
                "outside": int(box.get("outside")),
                "occluded": int(box.get("occluded")),
                "xtl": float(box.get("xtl")),
                "ytl": float(box.get("ytl")),
                "xbr": float(box.get("xbr")),
                "ybr": float(box.get("ybr")),
                "z_order": int(box.get("z_order")),
            }

            # Any extra <attribute> tags inside <box>
            for attr in box.findall("attribute"):
                attr_name = attr.get("name")
                attr_value = attr.text.strip() if attr.text else ""
                row[attr_name] = attr_value

            rows.append(row)

    df = pd.DataFrame(rows)
    return df

def mov_to_tensor(video_path):
    """
    Reads a .mov file and returns a torch tensor with shape:
    (T, C, H, W) and values in [0, 1].
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    # tv_io.read_video returns:
    #   video: (T, H, W, C) in uint8
    video, _, _ = tv_io.read_video(video_path, pts_unit="sec")

    # Normalize to [0, 1] and move channels to (T, C, H, W)
    video = video.float() / 255.0
    video = video.permute(0, 3, 1, 2)

    return video

class CustomBaseball(Dataset):
    """
    Simple dataset that:
      - Pairs each XML file with its matching .mov video
      - Loads the video into a tensor
      - Loads the annotations into a DataFrame

    Assumes:
      - XML files live in `annotation_dir`
      - Video files live in `video_dir`
      - Matching is done by filename stem:
          example_001.xml  -> example_001.mov
    """

    def __init__(self, annotation_dir, video_dir, video_ext=".mov"):
        self.annotation_dir = annotation_dir
        self.video_dir = video_dir
        self.video_ext = video_ext

        # Find all XML annotation files
        xml_files = [
            f for f in os.listdir(annotation_dir) if f.lower().endswith(".xml")
        ]

        # Build a list of (video_path, annotations_df)
        self.samples = []

        for xml_name in sorted(xml_files):
            xml_path = os.path.join(annotation_dir, xml_name)

            # Parse annotations for this XML
            ann_df = parse_xml_data(xml_path)

            # Assume video has the same stem as XML
            stem, _ = os.path.splitext(xml_name)
            video_name = stem + video_ext
            video_path = os.path.join(video_dir, video_name)

            if not os.path.exists(video_path):
                print(f"[WARN] No video found for {xml_name} at {video_path}. Skipping.")
                continue

            self.samples.append((video_path, ann_df))

        if len(self.samples) == 0:
            raise RuntimeError(
                "No (XML, video) pairs found. "
                "Check your folder paths and filename matching."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path, ann_df = self.samples[idx]

        # Load video as tensor (T, C, H, W)
        video_tensor = mov_to_tensor(video_path)

        # Return video, annotations, and path
        return video_tensor, ann_df, video_path


if __name__ == "__main__":
    # Adjust these paths as needed
    annotation_dir = os.path.join(os.getcwd(), "Annotated videos", "Annotations")
    video_dir = os.path.join(os.getcwd(), "Raw Videos")

    dataset = BASEBALLS(
        annotation_dir=annotation_dir,
        video_dir=video_dir,
        video_ext=".mov",
    )

    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    # Grab just one batch to see what it looks like
    for videos, annotations, paths in loader:
        # videos: shape [B, T, C, H, W]
        print("Video batch shape:", videos.shape)
        print("Annotations type:", type(annotations))  # list of DataFrames
        print("First video path:", paths[0])
        break
