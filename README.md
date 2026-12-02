# Image Classifier — Teachable Machine on Streamlit Cloud

A web app that classifies an uploaded or captured photo with a model trained in
[Teachable Machine](https://teachablemachine.withgoogle.com).

**Live app:** _paste your Streamlit Cloud URL here_

## What is in this repository

| File | Why it is here |
|---|---|
| `app.py` | the Streamlit app — this is the entrypoint Streamlit Cloud runs |
| `model.savedmodel/` | the model, exactly as Teachable Machine exported it |
| `labels.txt` | class names, one per line, as `0 Cup` |
| `requirements.txt` | the Python packages Streamlit Cloud installs |
| `sample_images/` | a couple of pictures so the app works without a webcam |

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Classes

See `labels.txt`.

## Limitations

Trained on a small set of photographs for a university course. It has no "none of these"
class, so every image is forced into one of the classes above. The confidence threshold in
the sidebar makes it answer "Not sure" rather than guess.
