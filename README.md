
# 🎨 AI Hair Stylist Pro

**Advanced Hair Transformation System**  
Powered by **Google Gemini 2.0 Flash** and built with **Gradio UI**

-----------------------------------------------------------------------------------------------------------------

## 🚀 Overview

AI Hair Stylist Pro lets you visualize and transform your hair with ultra-realistic AI-powered edits. Upload your photo, describe your desired style (e.g., "platinum blonde pixie cut"), and get professional, high-quality results within seconds — all while preserving your natural facial features.

-----------------------------------------------------------------------------------------------------------------

## 🧠 Features

✅ **High-Resolution Hair Transformation**  
✅ **Face-Preserving AI**  
✅ **Color Harmony Based on Skin Tone**  
✅ **Real-Time Processing**  
✅ **Multi-Language Support (EN/TR)**  
✅ **Style Memory for Repeated Edits**  
✅ **Professional Suitability Analysis**  
✅ **Gemini 2.0 Flash Integration**  
✅ **Interactive Gradio Chat Interface**

-----------------------------------------------------------------------------------------------------------------

## 📷 Example Prompts

### 🎨 Color Transformations
- `Honey blonde highlights with natural roots`
- `Rich chocolate brown with subtle shine`
- `Auburn red with golden undertones`
- `Platinum blonde with dark roots`

### ✂️ Style Transformations
- `Modern shoulder-length layered bob`
- `Pixie cut with side-swept bangs`
- `Long beachy waves`
- `Straight hair with face-framing layers`

-----------------------------------------------------------------------------------------------------------------

## 🔧 Setup Instructions

### 🔑 Step 1: Get Gemini API Key

1. Visit: [https://ai.google.dev](https://ai.google.dev)
2. Click **"Get API Key"** and create a new key
3. Copy the key that starts with `AIza...`

### ⚙️ Step 2: Clone and Run

```bash
git clone https://github.com/yourusername/ai-hair-stylist-pro.git
cd ai-hair-stylist-pro
pip install -r requirements.txt
python app.py
```

-----------------------------------------------------------------------------------------------------------------

## 🌍 Language Support

- 🇺🇸 English
- 🇹🇷 Turkish

You can switch languages using the UI toggle at the top of the app.

-----------------------------------------------------------------------------------------------------------------

## 🖼️ How It Works

1. Upload a **clear, front-facing photo**
2. Enter a detailed transformation request (color, style, texture, etc.)
3. AI transforms your hairstyle and shows:
   - Edited image
   - Professional evaluation (face harmony, realism, modernity)
4. Iterate and try new styles as many times as you want

-----------------------------------------------------------------------------------------------------------------

## 📦 Tech Stack

- **Frontend**: [Gradio](https://gradio.app/)
- **Backend AI**: [Google Gemini 2.0 Flash API](https://ai.google.dev)
- **Languages**: Python 3.10+, PIL, NumPy
- **Deployment**: Local, Hugging Face Spaces, or Google Colab

-----------------------------------------------------------------------------------------------------------------

## 🛡️ Security Notice

- Your Gemini API key is **only used locally** in your browser session.
- It is **never shared or stored**.

-----------------------------------------------------------------------------------------------------------------

## 🧪 Developer Notes

### Local Development

```bash
python app.py
```

- Automatically finds a free port
- Opens in browser
- Enables debug mode and API logs

### Hugging Face Spaces

Use:

```python
server_name="0.0.0.0", server_port=7860
```

Set `SPACE_ID` as an environment variable for detection.

-----------------------------------------------------------------------------------------------------------------

## 🙋‍♀️ Contributions

Want to contribute hair styles, features, or languages?

- Fork the repo
- Add your improvements
- Submit a PR 💜

----------------------------------------------------------------------------------------------------------------- 

## 📄 License

MIT License  
© 2025 AI Hair Stylist Pro Contributors

-----------------------------------------------------------------------------------------------------------------

## ✨ Demo Screenshots (optional)

You can add screenshots of:

- Input and transformed image
- Chat interface
- Language switcher
- Evaluation scorecard

-----------------------------------------------------------------------------------------------------------------

## 🔗 Links

- 🔐 [Get Gemini API Key](https://ai.google.dev)
- 🖼️ [Gradio Documentation](https://www.gradio.app/guides/)
