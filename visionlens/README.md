# CV_PR3 - Morphology, Bitwise Ops, Histograms, YuNet Face Detection & YOLOv8

**Red & White Skill Education · Deep Learning · PR 3 (10 marks)**
**Author:** Herit

A real-time computer-vision pipeline in one Jupyter notebook: cheap classical image processing (morphology, bitwise operations, histograms) followed by two pretrained deep-learning detectors (YuNet for faces, YOLOv8n for objects), joined into one webcam stream and benchmarked.

## Video
Recorded explanation (face + screen, 5-10 min): **[ADD YOUR GOOGLE DRIVE / YOUTUBE LINK HERE]**
File name: `CV_PR3_Herit_GRID.mp4`

## Repository structure
```
CV_PR3/
├── CV_PR3.ipynb            # complete notebook (all 5 tasks)
├── CV_PR3.html             # HTML export of the executed notebook
├── README.md
├── requirements.txt
├── plots/                  # all figures used below
└── data/
    ├── images/             # static image pack (7 images)
    └── models/             # YuNet + YOLOv8n weights
```

## Data & model sources
| Item | Source | License |
| --- | --- | --- |
| Sample images (`lena.jpg`, `baboon.jpg`, `fruits.jpg`, `messi5.jpg`, `opencv-logo.png`) | [OpenCV samples/data](https://github.com/opencv/opencv/tree/master/samples/data) | BSD-3-Clause |
| Sample images (`bus.jpg`, `zidane.jpg`) | Bundled in the [Ultralytics](https://github.com/ultralytics/ultralytics) package (`ultralytics/assets`) | AGPL-3.0 |
| Noisy test image for morphology | Generated inside the notebook (fixed random seed) | - |
| Face detector `face_detection_yunet_2023mar.onnx` | [OpenCV Zoo - YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT |
| Object detector `yolov8n.pt` (COCO, 80 classes) | [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) | AGPL-3.0 |
| Live input | Laptop webcam (`cv2.VideoCapture(0)`); if none is found the notebook uses a demo clip made from `zidane.jpg` | - |

## Setup & preprocessing steps
1. Clone the repository and open a terminal in its folder.
2. Install the dependencies (the notebook also does this in cell 1.1):
   ```bash
   pip install -r requirements.txt
   ```
3. Check that OpenCV 5.0.0 is active: `python -c "import cv2; print(cv2.__version__)"`.
4. Keep the folder layout as shown above (`data/images`, `data/models`) so all paths work.
5. Open `CV_PR3.ipynb` in Jupyter and choose **Restart & Run All**. Press **q** in a live video window to stop it early.

Pre-processing used in the notebook: BGR to RGB conversion for plotting, grayscale conversion + threshold at 127 for the morphology input, and an optional morphological open + close to denoise camera frames before detection.

## The 5 topics
**Task 1 - Image I/O & Morphological Operations.** Erosion (local minimum), dilation (local maximum), opening and closing on a noisy binary image, compared across kernel shapes (rectangle / ellipse / cross) and sizes (3 / 5 / 9).
The result is judged by counting wrong pixels against the clean image.

**Task 2 - Bitwise Operations & Histograms.** AND / OR / XOR / NOT on two masks, a circular region of interest and a logo watermark, then gray and B/G/R histograms.
`cv2.convertScaleAbs` (alpha = contrast, beta = brightness) shows how the histogram spreads or shifts.

**Task 3 - Face Detection with YuNet.** `cv2.FaceDetectorYN` returns a box, 5 landmarks and a score for each face, on photos and on the live webcam.
A score-threshold experiment (0.5 / 0.7 / 0.9) and a Gaussian face-blur privacy filter complete the task.

**Task 4 - Object Detection with YOLO.** The pretrained YOLOv8n detects the 80 COCO classes in photos and on the webcam.
Confidence and IoU (NMS) thresholds are tuned, and detections are counted per class.

**Task 5 - Integrated Pipeline & Final Comparison.** YuNet (green) and YOLO (red) run on one stream, morphological pre-cleaning is tested on a noisy frame, FPS is benchmarked on the same 100 frames and all techniques are compared in one table.

## Results (plots)

### Task 1 - Morphology
![Morphology grid](plots/morphology_grid.png)
*Original noisy binary image, erosion, dilation, opening and closing (5x5 kernel).*

![Kernel comparison](plots/kernel_comparison_grid.png)
*Opening + closing with rectangle / ellipse / cross kernels of 3x3, 5x5 and 9x9. The 3x3 rectangle had the fewest wrong pixels (94); the 9x9 kernels damage the outlines.*

### Task 2 - Bitwise operations & histograms
![Bitwise operations](plots/bitwise_operations.png)
*Circle and rectangle masks with AND, OR, XOR and NOT.*

![Histogram comparison](plots/histogram_comparison.png)
*Original, brighter (alpha 1.5, beta 30) and darker (alpha 0.7, beta -30) image with their gray histograms: beta shifts the histogram, alpha changes its spread.*

### Task 3 - YuNet face detection
![Face detection](plots/face_detection_comparison.png)
*YuNet boxes, 5 landmarks and confidence scores on four photos (hat occlusion, small face, side view, distant faces).*

![Threshold experiment](plots/face_threshold_experiment.png)
*Score threshold 0.5 / 0.7 / 0.9 on messi5.jpg: 0.5 adds two false boxes (score 0.51) on blurry spectators.*

![Face blur](plots/face_blur_privacy.png)
*Privacy use-case: Gaussian blur applied only inside the detected face boxes.*

### Task 4 - YOLOv8 object detection
![YOLO detections](plots/yolo_detections.png)
*YOLOv8n boxes with class names and confidences on three photos.*

![YOLO thresholds](plots/yolo_threshold_tuning.png)
*Number of boxes kept for different `conf` and `iou` values (iou 1.0 = NMS switched off).*

![NMS duplicates](plots/yolo_nms_duplicates.png)
*`iou` 0.3 / 0.7 / 1.0 on zidane.jpg: a high `iou` keeps many duplicate boxes, a very low one can suppress a real object.*

![Class summary](plots/yolo_class_summary.png)
*Detections per COCO class over all test photos.*

### Task 5 - Integrated pipeline
![Integrated pipeline](plots/integrated_pipeline.png)
*One frame with YuNet faces (green, with landmarks) and YOLO objects (red, with labels).*

![FPS comparison](plots/fps_comparison.png)
*Average FPS of face detection, YOLO and the combined pipeline on the same 100 frames.*

![Results table](plots/results_table.png)
*Final comparison table of all techniques.*

## Final comparison table
| Technique | Type | What It Detects | Lighting Robustness | Approx. FPS | Best Use Case |
| --- | --- | --- | --- | --- | --- |
| Morphological operations | Classical | Nothing by itself - removes noise and fills holes in masks and frames | Medium - needs a good threshold first | ~2650 | Cleaning masks / noisy frames before a detector |
| Bitwise ops + histograms | Classical | Nothing by itself - extracts regions and measures brightness / contrast | Not a detector - used to diagnose lighting | ~2400 | ROI extraction, watermarking, exposure check |
| YuNet face detection | Deep Learning | Faces + 5 landmarks | Medium - faces found 2 / 1 / 1 (original / brighter / darker) | ~71 | Real-time face detection, privacy blur |
| YOLOv8n object detection | Deep Learning | 80 COCO classes (person, car, bottle, ...) | Medium-high - objects found 3 / 3 / 2 (original / brighter / darker) | ~14 | General real-time object detection and counting |

*FPS values depend on the machine (these were measured on a CPU-only run); re-run the notebook to get the numbers of your own laptop.*

## Key findings
- A noisy frame made YuNet miss both faces and YOLO invent extra objects; a light morphological open + close fixed most of it at almost zero cost.
- YuNet is much faster than YOLO, so YOLO decides the speed of the combined pipeline.
- In Ultralytics a **high** `iou` keeps duplicate boxes and a **low** `iou` removes more.

## Tools
Python 3 · Jupyter Notebook · OpenCV 5.0.0 (`opencv-python`, `opencv-contrib-python`) · Ultralytics YOLOv8 · NumPy · Pandas · Matplotlib
