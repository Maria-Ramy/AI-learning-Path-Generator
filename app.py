import streamlit as st
import os
from utils.embeddings import LearningPathRAG
from utils.chains import LevelAnalyzer, RoadmapGenerator
from utils.parser import RoadmapParser


# Page configuration
st.set_page_config(
    page_title="AI Learning Path Generator",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1E88E5;
        margin-bottom: 1rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .step-card {
    background-color: #f0f2f6;
    padding: 1.5rem;
    border-radius: 10px;
    margin: 1rem 0;
    border-left: 5px solid #1E88E5;
    color: #000000;
    }
    .info-box {
    background-color: #e3f2fd;
    padding: 1rem;
    border-radius: 5px;
    margin: 1rem 0;
    color: #000000;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables"""
    if 'roadmap_generated' not in st.session_state:
        st.session_state.roadmap_generated = False
    if 'roadmap_data' not in st.session_state:
        st.session_state.roadmap_data = None
    if 'analysis_result' not in st.session_state:
        st.session_state.analysis_result = None


@st.cache_resource
def load_rag_system():
    """Load and cache RAG system"""
    return LearningPathRAG()


def display_roadmap(roadmap_data):
    """Display the generated roadmap in a nice format"""
    st.markdown(f"""
    <div class='info-box'>
        <h2>🎯 Learning Roadmap: {roadmap_data['field'].replace('_', ' ').title()}</h2>
        <p><strong>Level:</strong> {roadmap_data['level'].title()}</p>
        <p><strong>Total Duration:</strong> {roadmap_data['total_duration']}</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("## 📚 Learning Steps")
    
    for i, step in enumerate(roadmap_data['steps'], 1):
        with st.container():
            st.markdown(f"""
            <div class='step-card'>
                <h3>Step {i}: {step['step']}</h3>
                <p><strong>📖 Resource:</strong> {step['resource']}</p>
                <p><strong>⏱️ Duration:</strong> {step['duration']}</p>
                {f"<p><strong>🔗 Link:</strong> <a href='{step['url']}' target='_blank'>{step['url']}</a></p>" if step.get('url') else ""}
            </div>
            """, unsafe_allow_html=True)
    
    # Download button
    roadmap_text = parser.format_output(roadmap_data)
    st.download_button(
        label="📥 Download Roadmap (Markdown)",
        data=roadmap_text,
        file_name=f"learning_roadmap_{roadmap_data['field']}.md",
        mime="text/markdown"
    )


# Initialize
init_session_state()
parser = RoadmapParser()

# Header
st.markdown("<h1 class='main-header'>🎓 AI Learning Path Generator</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>Get a personalized learning roadmap powered by AI</p>", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    
    # HuggingFace Token Input
    hf_token = st.text_input(
        "🤗 HuggingFace Token",
        type="password",
        help="Get your free token at https://huggingface.co/settings/tokens"
    )
    
    if hf_token:
        os.environ["HUGGINGFACE_TOKEN"] = hf_token
        st.success("✅ Token configured!")
    else:
        st.warning("⚠️ Please enter your HuggingFace token to use LLM features")
    
    st.markdown("---")
    st.markdown("## 📊 About")
    st.info("""
    This app uses:
    - **LangChain** for orchestration
    - **RAG** for knowledge retrieval
    - **HuggingFace** for LLM
    - **Streamlit** for UI
    - **FAISS** for vector search
    """)
    
    st.markdown("---")
    st.markdown("## 🔗 Quick Links")
    st.markdown("[📖 Documentation](https://github.com)")
    st.markdown("[🤗 HuggingFace](https://huggingface.co)")
    st.markdown("[🦜 LangChain](https://langchain.com)")

# Main content
tab1, tab2, tab3 = st.tabs(["🚀 Generate Roadmap", "📚 Browse Resources", "ℹ️ How It Works"])

with tab1:
    st.markdown("### Step 1: Tell us about yourself")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Field selection
        rag = load_rag_system()
        fields = rag.get_all_fields()
        field = st.selectbox(
            "🎯 What do you want to learn?",
            fields,
            format_func=lambda x: x.replace('_', ' ').title()
        )
    
    with col2:
        # Manual level selection (optional)
        manual_level = st.selectbox(
            "📊 Your current level (optional)",
            ["Auto-detect", "beginner", "intermediate", "advanced"]
        )
    
    # Current knowledge
    current_knowledge = st.text_area(
        "💭 Describe your current knowledge and experience",
        placeholder="E.g., I know basic Python but never worked with machine learning...",
        height=100
    )
    
    # Generate button
    if st.button("🎯 Generate My Learning Path", type="primary", use_container_width=True):
        if not current_knowledge:
            st.warning("⚠️ Please describe your current knowledge first!")
        elif not hf_token:
            st.warning("⚠️ Please enter your HuggingFace token in the sidebar!")
        else:
            with st.spinner("🔍 Analyzing your level..."):
                # Step 1: Analyze level
                try:
                    if manual_level != "Auto-detect":
                        level = manual_level
                        analysis = {
                            'level': level,
                            'justification': 'Manually selected',
                            'focus_areas': 'General skills'
                        }
                    else:
                        analyzer = LevelAnalyzer(hf_token)
                        analysis = analyzer.analyze(field, current_knowledge)
                        level = analysis['level']
                    
                    st.session_state.analysis_result = analysis
                    
                    # Display analysis
                    st.success(f"✅ Level identified: **{level.title()}**")
                    if analysis.get('justification'):
                        st.info(f"**Analysis:** {analysis['justification']}")
                    
                except Exception as e:
                    st.error(f"❌ Error analyzing level: {e}")
                    level = "beginner"
                    st.warning("Using beginner level as fallback")
                    analysis = {'level': level, 'focus_areas': 'Fundamentals'}
            
            with st.spinner("📚 Retrieving relevant resources..."):
                # Step 2: RAG retrieval
                try:
                    retrieved = rag.retrieve(field, level=level, k=5)
                    st.info(f"📖 Found {len(retrieved)} relevant resources")
                except Exception as e:
                    st.error(f"❌ Error retrieving resources: {e}")
                    retrieved = []
            
            with st.spinner("🎓 Generating your personalized roadmap..."):
                # Step 3: Generate roadmap
                try:
                    generator = RoadmapGenerator(hf_token)
                    roadmap_text = generator.generate(
                        field=field,
                        level=level,
                        focus_areas=analysis.get('focus_areas', 'General skills'),
                        retrieved_resources=retrieved
                    )
                    
                    # Step 4: Parse output
                    roadmap_data = parser.parse(roadmap_text, field=field, level=level)
                    
                    # If parsing gave minimal results, use retrieved resources
                    if len(roadmap_data['steps']) < 3 and retrieved:
                        roadmap_data['steps'] = retrieved[:7]
                    
                    st.session_state.roadmap_data = roadmap_data
                    st.session_state.roadmap_generated = True
                    
                    st.success("✅ Roadmap generated successfully!")
                    
                except Exception as e:
                    st.error(f"❌ Error generating roadmap: {e}")
                    # Fallback to retrieved resources
                    if retrieved:
                        roadmap_data = {
                            'field': field,
                            'level': level,
                            'total_duration': 'Varies',
                            'steps': retrieved
                        }
                        st.session_state.roadmap_data = roadmap_data
                        st.session_state.roadmap_generated = True
                        st.warning("Using retrieved resources as fallback")
    
    # Display roadmap if generated
    if st.session_state.roadmap_generated and st.session_state.roadmap_data:
        st.markdown("---")
        display_roadmap(st.session_state.roadmap_data)

with tab2:
    st.markdown("### 📚 Browse All Learning Resources")
    
    rag = load_rag_system()
    fields = rag.get_all_fields()
    
    browse_field = st.selectbox(
        "Select Field",
        fields,
        format_func=lambda x: x.replace('_', ' ').title(),
        key="browse_field"
    )
    
    browse_level = st.selectbox(
        "Select Level",
        ["beginner", "intermediate", "advanced"],
        key="browse_level"
    )
    
    resources = rag.get_resources_by_field_and_level(browse_field, browse_level)
    
    if resources:
        st.markdown(f"### {browse_level.title()} Resources for {browse_field.replace('_', ' ').title()}")
        
        for i, resource in enumerate(resources, 1):
            with st.expander(f"📌 {resource['step']}"):
                st.markdown(f"""
                **Resource:** {resource['resource']}  
                **Duration:** {resource['duration']}  
                **Link:** [{resource.get('url', 'N/A')}]({resource.get('url', '#')})
                """)
    else:
        st.info("No resources found for this combination")

with tab3:
    st.markdown("### ℹ️ How It Works")
    
    st.markdown("""
    ## 🔄 The Process
    
    This AI Learning Path Generator uses a sophisticated pipeline:
    
    ### 1. **Level Analysis** 🔍
    - Uses LangChain + HuggingFace LLM
    - Analyzes your current knowledge
    - Classifies you as beginner/intermediate/advanced
    
    ### 2. **RAG (Retrieval-Augmented Generation)** 📚
    - Embeds learning resources using Sentence Transformers
    - Stores embeddings in FAISS vector database
    - Retrieves most relevant resources for your level
    
    ### 3. **Roadmap Generation** 🎯
    - LLM generates personalized learning path
    - Combines your level + retrieved resources
    - Creates step-by-step roadmap
    
    ### 4. **Output Parsing** 📋
    - Custom parser extracts structured data
    - Formats as (Step, Resource, Duration)
    - Ready for display and download
    
    ## 🛠️ Technologies Used
    
    - **Streamlit**: Web interface
    - **LangChain**: LLM orchestration
    - **HuggingFace**: Free LLM inference
    - **FAISS**: Vector similarity search
    - **Sentence Transformers**: Text embeddings
    - **Ngrok**: (Optional) Public deployment
    
    ## 🚀 Getting Started
    
    1. Get a free HuggingFace token: https://huggingface.co/settings/tokens
    2. Enter it in the sidebar
    3. Describe what you want to learn
    4. Get your personalized roadmap!
    
    ## 📝 Tips
    
    - Be specific about your current knowledge
    - Mention any related experience
    - Choose the field that best matches your goal
    - Download your roadmap for offline reference
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>Made with ❤️ using LangChain, RAG, Streamlit & HuggingFace</p>
    <p>Free and Open Source • No API costs</p>
</div>
""", unsafe_allow_html=True)
