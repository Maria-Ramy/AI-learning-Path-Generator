import re
from typing import List, Dict, Optional
from langchain.output_parsers import PydanticOutputParser
from langchain.pydantic_v1 import BaseModel, Field


class LearningStep(BaseModel):
    """Single learning step in the roadmap"""
    step: str = Field(description="The learning step/topic")
    resource: str = Field(description="Recommended learning resource")
    duration: str = Field(description="Estimated time to complete")
    url: Optional[str] = Field(description="URL to the resource", default="")


class LearningRoadmap(BaseModel):
    """Complete learning roadmap"""
    field: str = Field(description="Learning field/domain")
    level: str = Field(description="Current skill level")
    total_duration: str = Field(description="Total estimated duration")
    steps: List[LearningStep] = Field(description="List of learning steps")


class RoadmapParser:
    """Parser for converting LLM output to structured roadmap"""
    
    def __init__(self):
        self.pydantic_parser = PydanticOutputParser(pydantic_object=LearningRoadmap)
    
    def get_format_instructions(self) -> str:
        """Get formatting instructions for LLM"""
        return """
Please format your response as follows:

FIELD: [Learning field]
LEVEL: [Current level]
TOTAL_DURATION: [Total estimated time]

STEPS:
1. Step: [Topic/Skill]
   Resource: [Learning resource name]
   Duration: [Time needed]
   URL: [Optional link]

2. Step: [Topic/Skill]
   Resource: [Learning resource name]
   Duration: [Time needed]
   URL: [Optional link]

... continue for all steps
"""
    
    def parse(self, text: str, field: str = "", level: str = "") -> Dict:
        """
        Parse LLM output into structured format
        
        Args:
            text: Raw LLM output
            field: Learning field
            level: Skill level
        
        Returns:
            Dictionary with parsed roadmap
        """
        try:
            # Try to extract structured information
            steps = []
            
            # Pattern to match steps (flexible)
            step_pattern = r'(?:Step|STEP|\d+\.)\s*:?\s*(.+?)(?:\n|$)'
            resource_pattern = r'(?:Resource|RESOURCE)\s*:?\s*(.+?)(?:\n|$)'
            duration_pattern = r'(?:Duration|DURATION)\s*:?\s*(.+?)(?:\n|$)'
            url_pattern = r'(?:URL|Link|LINK)\s*:?\s*(.+?)(?:\n|$)'
            
            # Split by step numbers or "Step:"
            sections = re.split(r'\n(?=\d+\.|Step:|STEP:)', text)
            
            for section in sections:
                if not section.strip():
                    continue
                
                step_match = re.search(step_pattern, section, re.IGNORECASE)
                resource_match = re.search(resource_pattern, section, re.IGNORECASE)
                duration_match = re.search(duration_pattern, section, re.IGNORECASE)
                url_match = re.search(url_pattern, section, re.IGNORECASE)
                
                if step_match:
                    step_data = {
                        'step': step_match.group(1).strip(),
                        'resource': resource_match.group(1).strip() if resource_match else "Self-study",
                        'duration': duration_match.group(1).strip() if duration_match else "Varies",
                        'url': url_match.group(1).strip() if url_match else ""
                    }
                    steps.append(step_data)
            
            # If no steps found, try alternative parsing
            if not steps:
                steps = self._fallback_parse(text)
            
            # Calculate total duration
            total_duration = self._calculate_total_duration(steps)
            
            return {
                'field': field,
                'level': level,
                'total_duration': total_duration,
                'steps': steps
            }
        
        except Exception as e:
            print(f"⚠️ Parsing error: {e}")
            return {
                'field': field,
                'level': level,
                'total_duration': 'Unknown',
                'steps': self._fallback_parse(text)
            }
    
    def _fallback_parse(self, text: str) -> List[Dict]:
        """Fallback parser when structured parsing fails"""
        steps = []
        lines = text.split('\n')
        
        current_step = {}
        for line in lines:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            # Check if it's a numbered line or bullet point
            if re.match(r'^\d+\.|\*|-|•', line):
                if current_step:
                    steps.append(current_step)
                
                # Extract step name
                step_text = re.sub(r'^\d+\.|\*|-|•', '', line).strip()
                current_step = {
                    'step': step_text,
                    'resource': 'Multiple resources available',
                    'duration': 'Varies',
                    'url': ''
                }
        
        if current_step:
            steps.append(current_step)
        
        return steps if steps else [
            {
                'step': 'Custom learning path',
                'resource': 'Consult with mentors',
                'duration': 'Varies',
                'url': ''
            }
        ]
    
    def _calculate_total_duration(self, steps: List[Dict]) -> str:
        """Calculate total duration from all steps"""
        total_weeks = 0
        
        for step in steps:
            duration = step.get('duration', '')
            # Extract number of weeks
            match = re.search(r'(\d+)\s*week', duration, re.IGNORECASE)
            if match:
                total_weeks += int(match.group(1))
        
        if total_weeks > 0:
            if total_weeks >= 52:
                years = total_weeks // 52
                weeks = total_weeks % 52
                return f"{years} year(s)" + (f" {weeks} weeks" if weeks > 0 else "")
            return f"{total_weeks} weeks"
        
        return "Varies based on pace"
    
    def format_output(self, roadmap: Dict) -> str:
        """Format roadmap for display"""
        output = f"""
# 🎯 Learning Roadmap: {roadmap['field'].replace('_', ' ').title()}

**Level:** {roadmap['level'].title()}  
**Total Duration:** {roadmap['total_duration']}

---

## 📚 Learning Steps

"""
        for i, step in enumerate(roadmap['steps'], 1):
            output += f"""
### {i}. {step['step']}
- **Resource:** {step['resource']}
- **Duration:** {step['duration']}
"""
            if step.get('url'):
                output += f"- **Link:** {step['url']}\n"
            output += "\n"
        
        return output


if __name__ == "__main__":
    # Test the parser
    parser = RoadmapParser()
    print(parser.get_format_instructions())
