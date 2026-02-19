# 🚀 Complete Step-by-Step Guide: AI Learning Path Generator

## 📋 Table of Contents
1. [Google Colab Setup](#google-colab-setup)
2. [Converting to .py Files](#converting-to-py-files)
3. [GitHub Setup](#github-setup)
4. [Local Development](#local-development)
5. [Deployment](#deployment)

---

## 1️⃣ Google Colab Setup

### Step 1: Create a New Colab Notebook

Go to [Google Colab](https://colab.research.google.com/) and create a new notebook.

### Step 2: Install Dependencies

```python
# Cell 1: Install all required packages
!pip install streamlit==1.31.0
!pip install langchain==0.1.0
!pip install langchain-community==0.0.13
!pip install huggingface-hub==0.20.0
!pip install sentence-transformers==2.3.1
!pip install faiss-cpu==1.7.4
!pip install pyngrok==7.0.1
!pip install chromadb==0.4.22
!pip install transformers==4.36.0
```

### Step 3: Create Project Structure

```python
# Cell 2: Create directories
!mkdir -p ai_learning_path_generator/utils
!mkdir -p ai_learning_path_generator/data
```

### Step 4: Create Data File

```python
# Cell 3: Create learning_resources.json
%%writefile ai_learning_path_generator/data/learning_resources.json
{
  "ai_fundamentals": {
    "beginner": [
      {
        "step": "Introduction to AI and Machine Learning",
        "resource": "Andrew Ng's Machine Learning Course (Coursera)",
        "duration": "4 weeks",
        "url": "https://www.coursera.org/learn/machine-learning"
      },
      {
        "step": "Python for Data Science",
        "resource": "Python Data Science Handbook (Free Online)",
        "duration": "2 weeks",
        "url": "https://jakevdp.github.io/PythonDataScienceHandbook/"
      }
    ],
    "intermediate": [
      {
        "step": "Deep Learning Specialization",
        "resource": "Deep Learning by Andrew Ng (Coursera)",
        "duration": "12 weeks",
        "url": "https://www.coursera.org/specializations/deep-learning"
      }
    ],
    "advanced": [
      {
        "step": "Advanced Deep Learning",
        "resource": "Fast.ai Deep Learning for Coders",
        "duration": "10 weeks",
        "url": "https://course.fast.ai/"
      }
    ]
  }
}
```

### Step 5: Create Utils Files

```python
# Cell 4: Create __init__.py
%%writefile ai_learning_path_generator/utils/__init__.py
# Empty init file
```

```python
# Cell 5: Create embeddings.py
%%writefile ai_learning_path_generator/utils/embeddings.py
"""RAG System with FAISS"""
import json
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

class LearningPathRAG:
    def __init__(self, data_path: str = "data/learning_resources.json"):
        self.data_path = data_path
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = None
        self.documents = []
        self.metadata = []
        self._load_and_index_data()
    
    def _load_and_index_data(self):
        try:
            with open(self.data_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            for field, levels in data.items():
                for level, resources in levels.items():
                    for resource in resources:
                        doc_text = f"{field} {level}: {resource['step']}"
                        self.documents.append(doc_text)
                        self.metadata.append({
                            'field': field,
                            'level': level,
                            'step': resource['step'],
                            'resource': resource['resource'],
                            'duration': resource['duration'],
                            'url': resource.get('url', '')
                        })
            
            embeddings = self.model.encode(self.documents)
            dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatL2(dimension)
            self.index.add(np.array(embeddings).astype('float32'))
            
        except Exception as e:
            print(f"Error loading data: {e}")
```

### Step 6: Create Main App

```python
# Cell 6: Create app.py
%%writefile ai_learning_path_generator/app.py
import streamlit as st
import os
from utils.embeddings import LearningPathRAG

st.set_page_config(
    page_title="AI Learning Path Generator",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 AI Learning Path Generator")
st.write("Get a personalized learning roadmap powered by AI")

# Initialize RAG
@st.cache_resource
def load_rag():
    return LearningPathRAG()

rag = load_rag()

# User input
field = st.selectbox("What do you want to learn?", ["ai_fundamentals", "web_development"])
level = st.selectbox("Your current level:", ["beginner", "intermediate", "advanced"])

if st.button("Generate Roadmap"):
    results = rag.retrieve(field, level=level, k=5)
    
    st.success(f"✅ Found {len(results)} resources!")
    
    for i, res in enumerate(results, 1):
        st.markdown(f"### Step {i}: {res['step']}")
        st.write(f"**Resource:** {res['resource']}")
        st.write(f"**Duration:** {res['duration']}")
        if res['url']:
            st.write(f"**Link:** {res['url']}")
        st.markdown("---")
```

### Step 7: Run in Colab with Ngrok

```python
# Cell 7: Setup and run Streamlit with ngrok
!npm install -g localtunnel

# Run streamlit in background
import subprocess
import threading
import time

def run_streamlit():
    subprocess.run(["streamlit", "run", "ai_learning_path_generator/app.py", 
                    "--server.port", "8501", "--server.headless", "true"])

thread = threading.Thread(target=run_streamlit)
thread.start()

time.sleep(10)  # Wait for Streamlit to start

# Setup ngrok
from pyngrok import ngrok

# Get ngrok auth token from https://dashboard.ngrok.com/get-started/your-authtoken
ngrok.set_auth_token("YOUR_NGROK_TOKEN")  # Replace with your token

public_url = ngrok.connect(8501)
print(f"🚀 Your app is live at: {public_url}")
```

---

## 2️⃣ Converting to .py Files

### Method 1: Using %%writefile (Already done above)

The `%%writefile` magic command automatically creates .py files.

### Method 2: Manual Download from Colab

```python
# Download all files as zip
!zip -r ai_learning_path_generator.zip ai_learning_path_generator/

from google.colab import files
files.download('ai_learning_path_generator.zip')
```

### Method 3: Copy Individual Files

```python
# Download each file separately
from google.colab import files

files.download('ai_learning_path_generator/app.py')
files.download('ai_learning_path_generator/utils/embeddings.py')
# ... repeat for other files
```

---

## 3️⃣ GitHub Setup

### Step 1: Create GitHub Repository

1. Go to [GitHub](https://github.com)
2. Click "New Repository"
3. Name it: `ai-learning-path-generator`
4. Make it Public
5. **Do NOT** initialize with README (we have our own)

### Step 2: Setup Git in Colab

```python
# Configure git
!git config --global user.email "your-email@example.com"
!git config --global user.name "Your Name"
```

### Step 3: Initialize and Push

```python
# Navigate to project directory
%cd ai_learning_path_generator

# Initialize git
!git init

# Add all files
!git add .

# Commit
!git commit -m "Initial commit: AI Learning Path Generator"

# Add remote (replace YOUR_USERNAME)
!git remote add origin https://github.com/YOUR_USERNAME/ai-learning-path-generator.git

# Push to GitHub
!git push -u origin main
```

### Alternative: Using GitHub Token

If you need authentication:

```python
# Get token from: https://github.com/settings/tokens

TOKEN = "your_github_token"
USERNAME = "your_username"
REPO = "ai-learning-path-generator"

!git remote add origin https://{TOKEN}@github.com/{USERNAME}/{REPO}.git
!git push -u origin main
```

---

## 4️⃣ Local Development

### Step 1: Clone from GitHub

```bash
git clone https://github.com/YOUR_USERNAME/ai-learning-path-generator.git
cd ai-learning-path-generator
```

### Step 2: Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run Locally

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 5️⃣ Deployment Options

### Option 1: Streamlit Cloud (Recommended - FREE!)

1. Push code to GitHub
2. Go to [Streamlit Cloud](https://streamlit.io/cloud)
3. Click "New app"
4. Select your repository
5. Main file: `app.py`
6. Click "Deploy"

**Add Secrets:**
- Go to App Settings → Secrets
- Add your HuggingFace token:
```toml
HUGGINGFACE_TOKEN = "your_token_here"
```

### Option 2: Heroku

```bash
# Create Procfile
echo "web: streamlit run app.py --server.port=$PORT" > Procfile

# Create runtime.txt
echo "python-3.10.12" > runtime.txt

# Deploy
heroku create your-app-name
git push heroku main
```

### Option 3: Railway.app

1. Connect GitHub repo
2. Add environment variables
3. Deploy automatically

### Option 4: Local with Ngrok

```bash
# Terminal 1
streamlit run app.py

# Terminal 2
ngrok http 8501
```

---

## 📝 Complete Checklist

### ✅ Colab Setup
- [ ] Install all dependencies
- [ ] Create project structure
- [ ] Write all Python files
- [ ] Test RAG system
- [ ] Run with Streamlit + Ngrok

### ✅ GitHub Upload
- [ ] Create GitHub repository
- [ ] Configure git
- [ ] Push all files
- [ ] Add README.md
- [ ] Add .gitignore

### ✅ Local Development
- [ ] Clone repository
- [ ] Create virtual environment
- [ ] Install dependencies
- [ ] Test locally

### ✅ Deployment
- [ ] Choose deployment platform
- [ ] Add environment variables
- [ ] Deploy successfully
- [ ] Test live app

---

## 🆘 Common Issues & Solutions

### Issue 1: ModuleNotFoundError

**Solution:**
```bash
pip install --upgrade -r requirements.txt
```

### Issue 2: FAISS Installation Error

**Solution:**
```bash
# Use CPU version
pip install faiss-cpu

# Or for GPU
pip install faiss-gpu
```

### Issue 3: Streamlit Not Running in Colab

**Solution:**
```python
# Install pyngrok
!pip install pyngrok

# Use threading
import threading
def run_app():
    !streamlit run app.py --server.headless true
    
threading.Thread(target=run_app).start()
```

### Issue 4: GitHub Authentication

**Solution:**
```bash
# Use personal access token
git remote set-url origin https://TOKEN@github.com/USERNAME/REPO.git
```

---

## 📚 Additional Resources

- [Streamlit Documentation](https://docs.streamlit.io/)
- [LangChain Documentation](https://python.langchain.com/)
- [HuggingFace Hub](https://huggingface.co/)
- [FAISS Documentation](https://faiss.ai/)
- [Ngrok Documentation](https://ngrok.com/docs)

---

## 🎉 You're Done!

You now have:
✅ Complete AI Learning Path Generator
✅ Code on GitHub
✅ Deployed web app
✅ Understanding of LangChain, RAG, and Streamlit

**Next Steps:**
- Add more learning resources
- Implement fine-tuning for custom domains
- Add user authentication
- Create a database for user roadmaps
- Integrate with learning platforms APIs

---

**Need Help?** Open an issue on GitHub or contact me!

**Happy Learning! 🚀**
