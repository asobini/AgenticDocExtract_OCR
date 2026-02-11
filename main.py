import os
from dotenv import load_dotenv
from pyparsing import Combine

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
show_text = False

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

ocr_regions: List[OCRRegion] = [] # Create instance of OCRRegion dataclass 
                                 #for each detected text region and store in a list
for text, score, box in zip(texts, scores, boxes):
    ocr_regions.append(OCRRegion(
        text=text, 
        bbox=box.astype(int).tolist(), 
        confidence=score
    ))

print(f"Stored {len(ocr_regions)} OCR regions")

#####
# LayoutLM Reading order, LayoutReader which uses LayoutLMv3 model
from transformers import LayoutLMv3ForTokenClassification, LayoutLMvForTokenClassification
from helpers import boxes2inputs, prepare_inputs, parse_logits

# Load Layoutreader model
print('Loading LayoutReader model...')
model_slug = "hantian/layoutreader"
layout_model = LayoutLMv3ForTokenClassification.from_pretrained(model_slug) 
print('Model loaded successfully.')

## Determine reading order
#functon to determine reading order from OCR results using LayoutReader
def get_reading_order(ocr_regions):
    """
    Use LayoutReader to determine reading order of OCR regions.
    Returns a list of reading order positions for each region index.    
    """
    # 1. Calculate image dimensions from bounding boxes (with some padding)
    max_x_coord = max_y_coord = 0
    for region in ocr_regions:
        x1, y1, x2, y2 = region.bbox_xyxy
        max_x_coord = max(max_x_coord, x2)
        max_y_coord = max(max_y_coord, y2)

    image_width = max_x_coord * 1.05  # Add 5% padding
    image_height = max_y_coord * 1.05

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

import matplotlib.patches as patches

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
    indexed_regions.sort(key=lambda x: x[0])  # Sort by reading order position (x[0])
    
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

@dataclass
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

##### AGENT TOOL INTEGRATION
# Two specialized VLM tools for agents: Analyze Chart and Analyze Table
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage

# initialize VLM for tools
vlm = ChatOpenAI(model="gpt-4o-mini, temperature=0")


######## CHART ANALYSIS TOOL PROMOPT
# Tool prompts
CHART_ANALYSIS_PROMPT = """You are a Chart Analysis specialist. 
Analyze this chart/figure image and extract:

1. **Chart Type**: (line, bar, scatter, pie, etc.)
2. **Title**: (if visible)
3. **Axes**: X-axis label, Y-axis label, and tick values
4. **Data Points**: Key values (peaks, troughs, endpoints)
5. **Trends**: Overall pattern description
6. **Legend**: (if present)

Return a JSON object with this structure:
```json
{{
  "chart_type": "...",
  "title": "...",
  "x_axis": {{"label": "...", "ticks": [...]}},
  "y_axis": {{"label": "...", "ticks": [...]}},
  "key_data_points": [...],
  "trends": "...",
  "legend": [...]
}}
```
"""
### TABLE ANALYSIS TOOL PROMPT
TABLE_ANALYSIS_PROMPT = """You are a Table Extraction specialist. 
Extract structured data from this table image.

1. **Identify Structure**: 
    - Column headers, row labels, data cells
2. **Extract All Data**: 
    - Preserve exact values and alignment
3. **Handle Special Cases**: 
    - Merged cells, empty cells (mark as null), multi-line headers

Return a JSON object with this structure:
```json
{{
  "table_title": "...",
  "column_headers": ["header1", "header2", ...],
  "rows": [
    {{"row_label": "...", "values": [val1, val2, ...]}},
    ...
  ],
  "notes": "any footnotes or source info"
}}
```
"""
## Call VLM with multimodal messages containing prompt and base64-encoded image. 
# The VLM will analyze the image based on the prompt and return the extracted information in JSON format.
def call_vlm_with_image(image_base64: str, prompt: str) -> str:
    """Call VLM with an image and prompt."""
    message = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{image_base64}"}
            }
        ]
    )
    response = vlm.invoke([message])
    return response.content


# Creating Analyze Chart tool, @tool.tool decorator is used to define a tool that can be called by agents.
@tool
def AnalyzeChart(region_id: int) -> str:
    """Analyze a chart or figure region using VLM. 
    Use this tool when you need to extract data from charts, graphs, or figures.
    
    Args:
        region_id: The ID of the layout region to analyze (must be a chart/figure type)
    
    Returns:
        JSON string with chart type, axes, data points, and trends
    """
    if region_id not in region_images:
        return f"Error: Region ID {region_id} not found. Available regions: {list(region_images.keys())}"
    
    region_data = region_images[region_id]

    if region_data['type'] not in ['chart', 'figure']:
        return f"Warning: Region {region_id} is type '{region_data['type']}', not a chart/figure. Proceeding anyway."
    
    result = call_vlm_with_image(region_data['base64'], CHART_ANALYSIS_PROMPT)
    return result

print("AnalyzeChart tool defined.")

#### CREATING ANALYZE TABLE TOOL
@tool
def AnalyzeTable(region_id: int) -> str:
    """
    Extract structured data from a table region using VLM.
    Use this tool when you need to extract tabular data 
    with headers and rows.
    
    Args:
        region_id: The ID of the layout region to analyze (must be a table type)
    
    Returns:
        JSON string with table headers, rows, and any notes
    """
    if region_id not in region_images:
        return f"Error: Region {region_id} not found. Available regions: {list(region_images.keys())}"
    
    region_data = region_images[region_id]
    
    if region_data['type'] != 'table':
        return f"Warning: Region {region_id} is type '{region_data['type']}', not a table. Proceeding anyway."
    
    result = call_vlm_with_image(region_data['base64'], TABLE_ANALYSIS_PROMPT)
    return result

print("AnalyzeTable tool defined")

#### TESTING THE Agentic Tools
#Test tools individually to verify VLM connection and prompt effectiveness
# Test the AnalyzeChart tool 
print("Testing AnalyzeChart...")
chart_regions = [r for r in layout_regions if r.region_type in ['chart', 'figure']]
if chart_regions:
    test_result = AnalyzeChart.invoke({"region_id": chart_regions[0].region_id})
    print(f"Chart analysis result:\n{test_result[:800]}...")
else:
    print("No chart regions found")

# Test agent table analyse tool
print("Testing AnalyzeTable...")
table_regions = [r for r in layout_regions if r.region_type == 'table']
if table_regions:
    test_result = AnalyzeTable.invoke({"region_id": table_regions[0].region_id})
    print(f"Table analysis result:\n{test_result[:500]}...")
else:
    print("No table regions found")


###### BUILDING THE LANGCHAIN AGENT to orchestrate all components
# 1 Receive question about document
# 2 Read system prompt with OCR text and layout info
# 3 Decide whether to answer from text or use tools
# 4 Call appropriate tools for visual content
# 5 Combine information into coherent response

## VARIFY DATA STRUCTURE FOR AGENT
ordered_text[0]

layout_regions[0]


#Prepare context for the agent
def format_ordered_text(ordered_text, max_items=50):
    """Format ordered text for the system prompt."""
    lines = []
    for item in ordered_text[:max_items]:
        lines.append(f"[{item['position']}] {item['text']}")
    
    if len(ordered_text) > max_items:
        lines.append(f"... and {len(ordered_text) - max_items} more text regions")
    
    return "\n".join(lines)

def format_layout_regions(layout_regions):
    """Format layout regions for the system prompt."""
    lines = []
    for region in layout_regions:
        lines.append(f"  - Region {region.region_id}: {region.region_type} (confidence: {region.confidence:.3f})")
    return "\n".join(lines)

# Create the formatted strings
ordered_text_str = format_ordered_text(ordered_text)
layout_regions_str = format_layout_regions(layout_regions)

print("Formatted context for agent:")
print(f"- Ordered text: {len(ordered_text_str)} chars")
print(f"- Layout regions: {len(layout_regions_str)} chars")


# System prompt for the agent
SYSTEM_PROMPT = f"""You are a Document Intelligence Agent. 
You analyze documents by combining OCR text with visual analysis tools.

## Document Text (in reading order)
The following text was extracted using OCR and ordered using LayoutLM.

{ordered_text_str}

## Document Layout Regions
The following regions were detected in the document:

{layout_regions_str}

## Your Tools
- **AnalyzeChart(region_id)**: 
    - Use for chart/figure regions to extract data points, axes, and trends
- **AnalyzeTable(region_id)**: 
    - Use for table regions to extract structured tabular data

## Instructions
1. For TEXT regions: 
    - Use the OCR text provided above (it's already extracted)
2. For TABLE regions: 
    - Use the AnalyzeTable tool to get structured data
3. For CHART/FIGURE regions: 
    - Use the AnalyzeChart tool to extract visual data

When answering questions about the document, 
use the appropriate tools to get accurate information.
"""

print("System prompt created")
print(f"Total length: {len(SYSTEM_PROMPT)} characters")


#### ASSEMBLING THE AGENT
# initialize the agent (using LangChain 0.1.x API)
tools = [AnalyzeChart, AnalyzeTable]

# LLM for the agent
agent_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_tool_calling_agent
from langchain.agents import AgentExecutor

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="agent_scratchpad"),  # This is where the agent will keep track of its thoughts and tool calls
        ("human", "{input}")                                # The user's question will be passed here when the agent is called
    ]   

)

agent = create_tool_calling_agent(agent_llm, tools, prompt) # Create the agent with the LLM, tools, and prompt

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True) # Create an executor to run the agent
# Wraps the agent in a loop, verbose=True will print the agent's thought process and tool calls


#### TESTING THE AGENT 
# Test with table extraction
response = agent_executor.invoke({
    "input": "Extract the data from the table in this document." 
             "Return it in a structured format."})
print("\n" + "="*60)
print("Agent Response:")
print("="*60)
print(response["output"])


# Test with chart analysis
# Test with chart analysis
response = agent_executor.invoke({
    "input": "Analyze the chart/figure in this document." 
    "What trends does it show?"})
print("\n" + "="*60)
print("Agent Response:")
print("="*60)
print(response["output"])
