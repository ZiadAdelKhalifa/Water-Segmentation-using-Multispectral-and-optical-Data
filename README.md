# Water Segmentation Using Multispectral & Optical Satellite Data

A Deep Learning **Semantic Segmentation** pipeline that detects water bodies from **12-band multispectral and optical satellite imagery** using a custom **U-Net** architecture built with **TensorFlow / Keras** and **Rasterio**.

---

## Pipeline Architecture

```mermaid
flowchart LR
    RAW[(12-Band Satellite GeoTIFFs & Binary Masks)] --> IO[Rasterio Multi-Band Reader & OpenCV/PIL]
    IO --> SPLIT[Train / Validation Split<br/>scikit-learn]
    SPLIT --> GEN[Custom Keras Sequence<br/>SatelliteDataGenerator - 256x256x12, Batch 8]
    GEN --> UNET[12-Channel U-Net<br/>Encoder -> Bottleneck -> Skip-Connected Decoder]
    UNET --> OPT[Adam lr=1e-4 + Binary Cross-Entropy]
    OPT --> MET[92.12% Train Acc / 91.41% Peak Val Acc]
```

---

## Key Features & Model Highlights

- **12-Channel Multispectral Input (`256 × 256 × 12`)**: Directly ingests full multispectral + optical GeoTIFF bands via `rasterio` instead of discarding non-RGB bands, preserving water-sensitive spectral signatures (such as NIR/SWIR).
- **Custom Memory-Safe Data Generator (`SatelliteDataGenerator`)**: Subclasses `tensorflow.keras.utils.Sequence` to stream and batch 12-channel satellite tiles and masks on the fly (`batch_size=8`, shuffled per epoch).
- **Custom U-Net Architecture**: Symmetric encoder-decoder convolutional network (`64 → 128 → 256 → ...`) with skip connections designed for pixel-level binary water segmentation.
- **Verified Training Performance (20 Epochs, Adam `1e-4`, Binary Cross-Entropy)**:
  - **Training Accuracy:** `92.12%` (`loss: 0.2297`)
  - **Peak Validation Accuracy:** `91.41%` (`val_loss: 0.2308`, Epoch 18)
  - **Final Validation Accuracy (Epoch 20):** `91.25%` (`val_loss: 0.2503`)

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Deep Learning** | TensorFlow / Keras (Custom 12-Channel U-Net, `Sequence` Data Generator) |
| **Geospatial & Vision** | `rasterio`, OpenCV (`cv2`), Pillow (`PIL`), NumPy |
| **Data & Visualization** | `pandas`, `scikit-learn` (`train_test_split`), `matplotlib` |

---

## Project Structure

```text
Water-Segmentation-using-Multispectral-and-optical-Data/
├── Water_Segmentation_using_Multispectral_and_optical_Data.ipynb   # End-to-end preprocessing, U-Net & training notebook
└── README.md
```

---

## Quickstart

### 1. Clone the Repository

```bash
git clone https://github.com/ZiadAdelKhalifa/Water-Segmentation-using-Multispectral-and-optical-Data.git
cd Water-Segmentation-using-Multispectral-and-optical-Data
```

### 2. Install Dependencies

```bash
pip install tensorflow rasterio opencv-python pillow numpy pandas scikit-learn matplotlib jupyter
```

### 3. Run the Notebook

1. Open `Water_Segmentation_using_Multispectral_and_optical_Data.ipynb` in **Google Colab** (GPU recommended) or **Jupyter Lab**.
2. Point `IMAGE_DIR` and `LABEL_DIR` to your multispectral GeoTIFF images and binary water masks directories.
3. Run all cells to visualize spectral bands, train the 12-channel U-Net, and evaluate segmentation accuracy.
