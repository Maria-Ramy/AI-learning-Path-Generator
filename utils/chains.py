from typing import Dict, List
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain_community.llms import HuggingFaceHub
import os


class LevelAnalyzer:
    """Chain to analyze user's current skill level"""
    
    def __init__(self, hf_token: str = None):
        self.hf_token = hf_token or os.getenv("HUGGINGFACE_TOKEN")
        
        # Use free HuggingFace model
        self.llm = HuggingFaceHub(
            repo_id="mistralai/Mistral-7B-Instruct-v0.2",
            huggingfacehub_api_token=self.hf_token,
            model_kwargs={"temperature": 0.7, "max_length": 512}
        )
        
        # Create prompt template
        template = """You are an expert learning advisor. Analyze the user's current skill level based on their description.

User wants to learn: {field}
User's current knowledge: {current_knowledge}

Based on this information, classify their level as: beginner, intermediate, or advanced.

Provide:
1. Level classification (beginner/intermediate/advanced)
2. Brief justification (2-3 sentences)
3. Key skills they should focus on

Format your response as:
LEVEL: [classification]
JUSTIFICATION: [your reasoning]
FOCUS_AREAS: [key skills to develop]
"""
        
        self.prompt = PromptTemplate(
            input_variables=["field", "current_knowledge"],
            template=template
        )
        
        self.chain = LLMChain(llm=self.llm, prompt=self.prompt)
    
    def analyze(self, field: str, current_knowledge: str) -> Dict[str, str]:
        """
        Analyze user's skill level
        
        Args:
            field: Learning field/domain
            current_knowledge: User's description of current knowledge
        
        Returns:
            Dictionary with level, justification, and focus areas
        """
        try:
            result = self.chain.run(field=field, current_knowledge=current_knowledge)
            
            # Parse the result
            level = "beginner"  # default
            justification = ""
            focus_areas = ""
            
            for line in result.split('\n'):
                if 'LEVEL:' in line.upper():
                    level_text = line.split(':', 1)[1].strip().lower()
                    if 'beginner' in level_text:
                        level = 'beginner'
                    elif 'intermediate' in level_text:
                        level = 'intermediate'
                    elif 'advanced' in level_text:
                        level = 'advanced'
                elif 'JUSTIFICATION:' in line.upper():
                    justification = line.split(':', 1)[1].strip()
                elif 'FOCUS_AREAS:' in line.upper() or 'FOCUS AREAS:' in line.upper():
                    focus_areas = line.split(':', 1)[1].strip()
            
            return {
                'level': level,
                'justification': justification,
                'focus_areas': focus_areas,
                'raw_output': result
            }
        
        except Exception as e:
            print(f"❌ Error in level analysis: {e}")
            return {
                'level': 'beginner',
                'justification': 'Unable to analyze. Starting with beginner level.',
                'focus_areas': 'Fundamentals',
                'raw_output': str(e)
            }


class RoadmapGenerator:
    """Chain to generate personalized learning roadmap"""
    
    def __init__(self, hf_token: str = None):
        self.hf_token = hf_token or os.getenv("HUGGINGFACE_TOKEN")
        
        # Use free HuggingFace model
        self.llm = HuggingFaceHub(
            repo_id="mistralai/Mistral-7B-Instruct-v0.2",
            huggingfacehub_api_token=self.hf_token,
            model_kwargs={"temperature": 0.7, "max_length": 1024}
        )
        
        # Create prompt template
        template = """You are an expert learning path designer. Create a detailed, personalized learning roadmap.

Field: {field}
Current Level: {level}
Focus Areas: {focus_areas}

Relevant Resources:
{retrieved_resources}

Create a step-by-step learning roadmap with 5-7 steps. For each step, provide:
- Step name/topic
- Recommended resource
- Estimated duration

Format each step as:
Step: [Topic name]
Resource: [Specific resource name]
Duration: [Time estimate]
URL: [Link if available]

Make the roadmap practical, achievable, and tailored to the {level} level.
"""
        
        self.prompt = PromptTemplate(
            input_variables=["field", "level", "focus_areas", "retrieved_resources"],
            template=template
        )
        
        self.chain = LLMChain(llm=self.llm, prompt=self.prompt)
    
    def generate(
        self, 
        field: str, 
        level: str, 
        focus_areas: str,
        retrieved_resources: List[Dict]
    ) -> str:
        """
        Generate learning roadmap
        
        Args:
            field: Learning field
            level: Skill level
            focus_areas: Key areas to focus on
            retrieved_resources: Resources from RAG system
        
        Returns:
            Generated roadmap text
        """
        try:
            # Format retrieved resources
            resources_text = "\n".join([
                f"- {r['step']} ({r['resource']}) - {r['duration']}"
                for r in retrieved_resources
            ])
            
            if not resources_text:
                resources_text = "No specific resources retrieved. Use general recommendations."
            
            result = self.chain.run(
                field=field,
                level=level,
                focus_areas=focus_areas,
                retrieved_resources=resources_text
            )
            
            return result
        
        except Exception as e:
            print(f"❌ Error in roadmap generation: {e}")
            # Return fallback roadmap
            return self._fallback_roadmap(field, level)
    
    def _fallback_roadmap(self, field: str, level: str) -> str:
        """Fallback roadmap when LLM fails"""
        return f"""
Step: Introduction to {field}
Resource: Online tutorials and documentation
Duration: 2-4 weeks

Step: Fundamentals and Core Concepts
Resource: Structured online courses
Duration: 4-6 weeks

Step: Hands-on Projects
Resource: Practice projects and exercises
Duration: 4-8 weeks

Step: Advanced Topics
Resource: Specialized courses and books
Duration: 8-12 weeks

Step: Real-world Applications
Resource: Portfolio projects
Duration: Ongoing
"""


if __name__ == "__main__":
    # Test the chains (requires HuggingFace token)
    print("LangChain chains module loaded successfully!")
