# LiDAR Insight

A Flask-based research application for analysing LiDAR return signal strength in relation to measurement range and ambient-light conditions.

## Project Components

- **Jupyter Notebook:** Supporting statistical analysis.
- **Analysis Pipeline:** Python-based data processing and statistical calculations.
- **Analysis Results:** Generated CSV files, charts, and animations.
- **Web Application:** Flask dashboard for presenting research findings.

## Technologies Used

- Python
- Flask
- SQLite
- Pandas
- NumPy
- Matplotlib
- HTML, CSS, and JavaScript

## Installation

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install the dependencies:

```bash
pip install -r web_app/requirements.txt
```

4. Obtain the original dataset and place it in the required local directory.
5. Run the application:

```bash
cd web_app
python app.py
```

6. Open the local URL displayed in the terminal.

## Dataset

Source: [Ouster LiDAR Drives – Hugging Face](https://huggingface.co/datasets/AD-Assurance-Lab/ouster-lidar-drives)

## Research Information

**Topic ID:** AUT-01

**Research Title:** Analysis of LiDAR Return Signal Strength in Relation to Measurement Range and Ambient-Light Conditions