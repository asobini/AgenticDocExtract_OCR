import os
from dotenv import load_dotenv

_ = load_dotenv(override=True)

from PIL import Image
from pathlib import Path
import cv2 # OpenCV for image processing and bounding box detection
import matplotlib.pyplot as plt # For visualizing the results
import numpy as np
from dataclasses import dataclass # For structured data representation and storage
from typing import List, Dict, Any # For type hinting and better code readability

from paddleocr import PaddleOCR # For OCR processing to extract text from images

# Initialize the OCR model PaddleOCR
ocr = PaddleOCR(lang="en")

# Laod image
image_path = "report_original.png"
Image.open(image_path).show()

## RUNNING OCR on a document
result = ocr.predict(image_path)
page = result[0] # Get the first page's OCR results

texts = page['rec_texts'] #recognize text strings
scores = page['rec_scores'] #confidence scores for each recognized text
boxes = page['rec_polys'] #bounding boxes for each recognized text

print(f"Extracted {len(texts)} text regions")
print("\nFirst 10 regions:")

for text, score, box in list(zip(texts, scores, boxes))[:10]:
    coords = box.astype(int).tolist()
    print(f"{text} | {score:.3f} | {coords}")
#####

## Visualize OCR bouding boxes

processed_img = page['doc_preprocessor_res']['output_img'] # Get the preprocessed image from the OCR results
img_plot = processed_img.copy() # Create a copy of the image for visualization

for text, box in zip(texts, boxes):
    pts = np.array(box, dtype=int)
    cv2.polylines(img_plot, [pts], True, (0, 255, 0), 2) # Draw bounding boxes on the image
    x, y = pts[0] # Get the top-left corner of the bounding box
    if show_text:
        cv2.putText(img_plot, text, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2) # Add recognized text above the bounding box

plt.figure(figsize=(8, 10))
plt.imshow(cv2.cvtColor(img_plot, cv2.COLOR_BGR2RGB)) # Convert BGR to RGB for correct color display
plt.axis("off")
plt.title("OCR Bounding Boxes with Text")
plt.show()

#### 
#### Structured OCR results with a dataclass
@dataclass
class OCRRegion:
    text: str
    bbox: list  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    confidence: float
    
    @property
    def bbox_xyxy(self):
        """Return bbox as [x1, y1, x2, y2] format."""
        x_coords = [p[0] for p in self.bbox]
        y_coords = [p[1] for p in self.bbox]
        return [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]

ocr_regions: List[OCRRegion] = []
for text, score, box in zip(texts, scores, boxes):
    ocr_regions.append(OCRRegion(
        text=text, 
        bbox=box.astype(int).tolist(), 
        confidence=score
    ))

print(f"Stored {len(ocr_regions)} OCR regions")

#####
# LayoutLM Reading order, LayoutReader which uses LayoutLMv3 model
from transformers import LayoutLMvForTokenClassification
from helpers import boxes2inputs, prepare_inputs, parse_logits

# Load Layoutreader model
print('Loading LayoutReader model...')
model_slug = "hantian/layoutreader" # You can replace this with your own model slug if you have a custom trained model
layout_model = LayoutLMvForTokenClassification.from_pretrained(model_slug)
print('Model loaded successfully.')

## Determine reading order
#functon to determine reading order from OCR results using LayoutReader
def get_reading_order(ocr_regions):
    """
    Use LayoutReader to determine reading order of OCR regions.
    Returns a list of reading order positions for each region index.    
    """
    # 1. Calculate image dimensions from bounding boxes (with some padding)
    max_x = max_y = 0
    for region in ocr_regions:
        x1, y1, x2, y2 = region.bbox_xyxy
        max_x = max(max_x, x2)
        max_y = max(max_y, y2)

    image_width = max_x * 1.05  # Add 5% padding
    image_height = max_y * 1.05

    # 2. Convert bboxes to LayoutReader format (normalized to 0-1000)
    boxes = []
    for region in ocr_regions:
        x1, y1, x2, y2 = region.bbox_xyxy
        # Normalize to 0-1000 range
        left = int((x1 / image_width) * 1000)
        top = int((y1 / image_height) * 1000)
        right = int((x2 / image_width) * 1000)
        bottom = int((y2 / image_height) * 1000)
        boxes.append([left, top, right, bottom])

     # 3. Prepare inputs
    inputs = boxes2inputs(boxes)
    inputs = prepare_inputs(inputs, layout_model)

    # Run inference
    logits = layout_model(**inputs).logits.cpu().squeeze(0)    # Get logits from the model

    # 5. Parse the model's outputs to get reading order
    reading_order = parse_logits(logits, len(boxes))

    return reading_order

##### GET READING ORDER
reading_order = get_reading_order(ocr_regions)

print(f"Reading order determined for {len(reading_order)} regions")
print(f"First 20 positons: {reading_order[:20]}")

### READING ORDER VISUALIZATION
### Visualize reading order with numbered overlays on each region. Number corresponds to reading order position (1 = first read, etc.)

import matplotlip.patches as patches

def visualize_reading_order(ocr_regions, image_array, reading_order, title="Reading Order Visualization"):
    """
    Visualize OCR regions with their reading order numbers using matplotlib
    
    :param ocr_regions: Description
    :param image_array: Description
    :param reading_order: Description
    :param title: Description
    """
    fig, ax = plt.subplots(figsize=(9, 12))
    ax.imshow(cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB))

    # Create a mapping of region index to reading order position
    order_map = {i: order for i, order in enumerate(reading_order)}

    for i, region in enumerate(ocr_regions):
        bbox = region.bbox
        if bbox and len(bbox) >= 4:
            # Draw polygon
            ax.add_patch(patches.Polygon(bbox, linewidth=2, edgecolor='green', facecolor='none', alpha=0.7))

            # Add reading order number in the center of the bounding box
            xs = [point[0] for point in bbox]
            ys = [point[1] for point in bbox]
            ax.text(sum(xs)/len(xs), sum(ys)/len(ys), 
                    str(order_map.get(i, i)), fontsize=12, color='red', ha='center', va='center', fontweight='bold')
            
    ax.set_title(title, fontsize=16)
    ax.axis('off')
    plt.tight_layout()
    plt.show()

### Visualize the reading order on the original image
### NOTE - PaddleOCR layout detection not yet active, so document structure may not be perfectly captured, but this will show the reading order as determined by LayoutReader based on the detected bounding boxes. 

visualize_reading_order(ocr_regions, processed_img, reading_order, title="LayoutReader Reading Order Visualization")

#### COMBINING OCR TEXT WITH READING ORDER
#    To combine the OCR text with the reading order, we can create a list of tuples where 
#    each tuple contains the text, its corresponding bounding box, confidence score, and reading order position. 
#    We can then sort this list based on the reading order to get the text in the correct sequence. 

def get_ordered_text(ocr_regions, reading_order):
    """
    Return OCR regions sorted by reading order
    with their text and confidence.
    """
    # 1. Create (reading_position, index, region) tuples and sort
    indexed_regions = [(reading_order[i], 
                        i, 
                        ocr_regions[i]) for i in range(len(ocr_regions))]
    
    # 2. Sort by reading position
    indexed_regions.sort(key=lambda x: x[0])  
    
    # 3. Extract ordered text info
    ordered_text = []
    for position, original_idx, region in indexed_regions:
        ordered_text.append({
            "position": position,
            "text": region.text,
            "confidence": region.confidence,
            "bbox": region.bbox_xyxy
        })
    
    return ordered_text

### Get the text in reading order
ordered_text = get_ordered_text(ocr_regions, reading_order)

print("Text in reading order:")
print("=" * 70)
ordered_text[:5]

# IDENTIFYING CONTENT TYPES USING LAYOUT DETECTION
#    With the reading order established, we can analyze the spatial relationships between the text regions to 
#   identify different content types such as headers, paragraphs, tables, etc. 
#    For example, we can look for regions that are larger and centered to identify potential headers, 
#   while clusters of smaller regions

from paddleocr import LayoutDetection

# Initialize layout detection
layout_engine = LayoutDetection()
# Run layout detection on the image to identify content types (e.g., headers, paragraphs, tables)

def process_document(image_path):
    """
    Get layout regions from the document.
    """
    layout_result = layout_engine.predict(image_path)

    regions = []
    for box in layout_result[0]['boxes']:
        regions.append({
            'label': box['label'],
            'score': box['score'],
            'bbox': box['coordinate'],  # [x1, y1, x2, y2]
        })
    
    # Sort by confidence
    regions = sorted(regions, key=lambda x: x['score'], reverse=True)
    return regions

#####
layout_results = process_document(image_path)

print(f"Detected {len(layout_results)} layout regions:")
for r in layout_results:
    print(f"  {r['label']:20} score: {r['score']:.3f}  bbox: {[int(x) for x in r['bbox']]}")

layout_results[0:5]

# LAYOUT REGION DATA CLASS
## Create a Layout Region dataclass to store the layout detection results in a structured format
class LayoutRegion:
    region_id: int
    region_type: str
    bbox: list  # [x1, y1, x2, y2]
    confidence: float
    
# Store layout regions in structured format
layout_regions: List[LayoutRegion] = []
for i, r in enumerate(layout_results):
    layout_regions.append(LayoutRegion(
        region_id=i,
        region_type=r['label'],
        bbox=[int(x) for x in r['bbox']],
        confidence=r['score']
    ))

print(f"Stored {len(layout_regions)} layout regions")

##VISUALIZE LAYOUT REGIONS
# Visualize layout detection 
from matplotlib import colormaps

def visualize_layout(image_path, layout_regions, min_confidence=0.5, 
                     title="Layout Detection"):
    """
    Visualize layout detection results using cv2 (same pattern as L2).
    """
    img = cv2.imread(image_path)
    img_plot = img.copy()
    
    # Get unique labels and generate colors
    labels = list(set(r.region_type for r in layout_regions))
    cmap = colormaps.get_cmap('tab20')
    color_map = {}
    for i, label in enumerate(labels):
        rgba = cmap(i % 20)
        color_map[label] = (int(rgba[2]*255), int(rgba[1]*255), int(rgba[0]*255))
    
    for region in layout_regions:
        if region.confidence < min_confidence:
            continue
            
        color = color_map[region.region_type]
        x1, y1, x2, y2 = region.bbox
        
        # Draw rectangle
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=int)
        cv2.polylines(img_plot, [pts], True, color, 2)
        
        # Add label
        text = f"{region.region_id}: {region.region_type} ({region.confidence:.2f})"
        cv2.putText(img_plot, text, (x1, y1-8), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    plt.figure(figsize=(12, 16))
    plt.imshow(cv2.cvtColor(img_plot, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title(title)
    plt.show()
    
    return img_plot

visualize_layout(image_path, layout_regions, 
                 min_confidence=0.5, title="PaddleOCR Layout Detection")

### 
# Cropping Text regions for agents tools
# images are base64-encoded for vision API compatibility

import base64
from io import BytesIO

# Crop and save layout regions for agent tools
def crop_region(image, bbox, padding=10):
    """Crop a region from image with optional padding."""
    x1, y1, x2, y2 = bbox
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(image.width, x2 + padding)
    y2 = min(image.height, y2 + padding)
    return image.crop((x1, y1, x2, y2))

def image_to_base64(img):
    """Convert PIL Image to base64 string."""
    buffer = BytesIO()
    img.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('utf-8')

# Load image for cropping
pil_image = Image.open(image_path)

# Store cropped regions in dictionary
region_images = {}
for region in layout_regions:
    cropped = crop_region(pil_image, region.bbox)
    region_images[region.region_id] = {
        'image': cropped,
        'base64': image_to_base64(cropped),
        'type': region.region_type,
        'bbox': region.bbox
    }

print(f"Cropped {len(region_images)} regions")

# Also store full image
full_image_base64 = image_to_base64(pil_image)


### Display all cropped regions available to the agent
# Show cropped regions
fig, axes = plt.subplots(5, 3, figsize=(15, 10))
axes = axes.flatten()

for i, (region_id, data) in enumerate(list(region_images.items())[:14]):
    axes[i].imshow(data['image'])
    axes[i].set_title(f"Region {region_id}: {data['type']}")
    axes[i].axis('off')

# Hide unused subplots
for j in range(i+1, len(axes)):
    axes[j].axis('off')

plt.tight_layout()
plt.show()

