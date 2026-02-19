# 🎓 AI Learning Path Generator

A personalized AI-powered learning roadmap generator using **LangChain**, **RAG**, **Streamlit**, and **HuggingFace** (completely free!).

## 🌟 Features

- **Level Analysis**: Automatically analyzes your current skill level using LLM
- **RAG System**: Retrieves relevant learning resources using vector embeddings
- **Personalized Roadmaps**: Generates custom step-by-step learning paths
- **Structured Output**: Parses LLM output into (Step, Resource, Duration) format
- **Web Interface**: Beautiful Streamlit UI
- **Free & Open Source**: Uses free HuggingFace models

## 🏗️ Architecture

```
User Input → Level Analyzer (LangChain + HF LLM)
                ↓
          Skill Level
                ↓
          RAG System (FAISS + Sentence Transformers)
                ↓
       Retrieved Resources
                ↓
          Roadmap Generator (LangChain + HF LLM)
                ↓
          Output Parser
                ↓
          Structured Roadmap (Step, Resource, Duration)
```

## 📦 Technologies

- **Streamlit**: Web application framework
- **LangChain**: LLM orchestration and chains
- **HuggingFace**: Free LLM inference (Mistral-7B)
- **FAISS**: Vector similarity search
- **Sentence Transformers**: Text embeddings
- **Ngrok**: (Optional) Public URL

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Get HuggingFace Token

1. Go to https://huggingface.co/settings/tokens
2. Create a free account
3. Generate a new token (read access is enough)

### 3. Run the App

```bash
streamlit run app.py
```

### 4. (Optional) Deploy with Ngrok

```bash
ngrok http 8501
```

## 📁 Project Structure

```
ai_learning_path_generator/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── data/
│   └── learning_resources.json    # Knowledge base
├── utils/
│   ├── __init__.py
│   ├── chains.py                  # LangChain chains
│   ├── parser.py                  # Output parser
│   └── embeddings.py              # RAG components
└── README.md
```

## 🔧 Components Explained

### 1. Level Analyzer (`utils/chains.py`)
- Uses LangChain to create LLM chain
- Analyzes user's current knowledge
- Outputs: beginner/intermediate/advanced

### 2. RAG System (`utils/embeddings.py`)
- Loads learning resources from JSON
- Creates embeddings using Sentence Transformers
- Stores in FAISS vector database
- Retrieves relevant resources based on query

### 3. Roadmap Generator (`utils/chains.py`)
- Takes level + retrieved resources
- Generates personalized learning path
- Uses HuggingFace LLM

### 4. Output Parser (`utils/parser.py`)
- Parses LLM output
- Extracts structured data
- Formats as (Step, Resource, Duration)

## 📝 Usage Example

1. **Enter your goal**: "I want to learn AI"
2. **Describe your level**: "I know Python basics but no ML experience"
3. **Get roadmap**:
   ```
   Step 1: Introduction to Machine Learning
   Resource: Andrew Ng's ML Course
   Duration: 4 weeks
   
   Step 2: Python for Data Science
   Resource: Python Data Science Handbook
   Duration: 2 weeks
   
   ... (more steps)
   ```

## 🎯 Key Concepts Demonstrated

### LangChain
- PromptTemplate
- LLMChain
- HuggingFaceHub integration

### RAG (Retrieval-Augmented Generation)
- Document embedding
- Vector storage (FAISS)
- Similarity search
- Context injection

### Output Parsing
- Custom parsers
- Structured output extraction
- Pydantic models

### Streamlit
- Interactive UI
- Session state
- File downloads
- Custom styling

## 🔄 Converting to .py from Colab

If you're working in Google Colab:

```python
# In Colab, create files using:
%%writefile app.py
# ... your code ...
```

Or download as .py:
```python
from google.colab import files
files.download('app.py')
```

## 📤 GitHub Upload

```bash
# Initialize git
git init

# Add files
git add .

# Commit
git commit -m "Initial commit: AI Learning Path Generator"

# Add remote
git remote add origin https://github.com/YOUR_USERNAME/ai-learning-path-generator.git

# Push
git push -u origin main
```

## 🌐 Deployment Options

### Local
```bash
streamlit run app.py
```

### Ngrok (Public URL)
```bash
# Terminal 1
streamlit run app.py

# Terminal 2
ngrok http 8501
```

### Streamlit Cloud (Free)
1. Push to GitHub
2. Go to https://streamlit.io/cloud
3. Connect GitHub repo
4. Deploy!

## 🆓 Free Resources Used

- **HuggingFace Inference API**: Free tier
- **Sentence Transformers**: Open source
- **FAISS**: Open source
- **Streamlit**: Free hosting on Streamlit Cloud
- **Ngrok**: Free tier for testing

## 🤝 Contributing

Feel free to:
- Add more learning resources to `data/learning_resources.json`
- Improve the UI
- Add more fields/domains
- Enhance the parser

## 📄 License

MIT License - Free to use and modify!

## 🙏 Acknowledgments

- LangChain team
- HuggingFace community
- Streamlit team
- All open-source contributors

---

**Made with ❤️ for learners everywhere**
