# talent_search_system.py
import os
import re
import json
import PyPDF2
import numpy as np
import pandas as pd
from datetime import datetime
from typing import List, Dict, Any, Tuple
import warnings
warnings.filterwarnings('ignore')

# For embedding and similarity search4
from sentence_transformers import SentenceTransformer
import faiss

# For NLP processing
import spacy
from spacy.matcher import Matcher

# For chatbot interface
import streamlit as st

class ResumeParser:
    """Parse PDF resumes and extract structured information"""
    
    def __init__(self):
        # Load spaCy model for NLP processing
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            raise Exception("Please install the spaCy model: python -m spacy download en_core_web_sm")
        
        self._setup_matchers()
        
    def _setup_matchers(self):
        """Set up pattern matchers for skills, experience, etc."""
        self.matcher = Matcher(self.nlp.vocab)
        
        # Skills patterns
        skills_patterns = [
            [{"LOWER": {"IN": ["python", "java", "javascript", "c++", "c#", "sql", "html", "css", 
                              "react", "angular", "vue", "node", "express", "django", "flask"]}}],
            [{"LOWER": {"IN": ["machine", "deep"]}}, {"LOWER": "learning"}],
            [{"LOWER": "data"}, {"LOWER": "analysis"}],
            [{"LOWER": "data"}, {"LOWER": "science"}],
            [{"LOWER": "project"}, {"LOWER": "management"}],
            [{"LOWER": "software"}, {"LOWER": "development"}],
            [{"LOWER": "web"}, {"LOWER": "development"}],
            [{"LOWER": "cloud"}, {"LOWER": "computing"}],
            [{"LOWER": "devops"}],
            [{"LOWER": "aws"}],
            [{"LOWER": "azure"}],
            [{"LOWER": "google"}, {"LOWER": "cloud"}],
            [{"LOWER": "docker"}],
            [{"LOWER": "kubernetes"}],
        ]
        
        for pattern in skills_patterns:
            self.matcher.add("SKILLS", [pattern])
            
        # Experience patterns
        experience_patterns = [
            [{"LIKE_NUM": True}, {"LOWER": {"IN": ["years", "year"]}}, {"LOWER": "of"}, {"LOWER": "experience"}],
            [{"LIKE_NUM": True}, {"LOWER": {"IN": ["years", "year"]}}, {"LOWER": "exp"}],
            [{"LOWER": {"IN": ["experience", "exp"]}}, {"LOWER": "of"}, {"LIKE_NUM": True}, {"LOWER": {"IN": ["years", "year"]}}],
        ]
        
        for pattern in experience_patterns:
            self.matcher.add("EXPERIENCE", [pattern])
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text content from PDF file"""
        text = ""
        try:
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                for page in reader.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            print(f"Error reading PDF {pdf_path}: {e}")
        return text
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize extracted text"""
        # Remove extra whitespace and special characters
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\w\s.,!?;:()\-]', '', text)
        return text.strip()
    
    def extract_skills(self, text: str) -> List[str]:
        """Extract skills from text using pattern matching"""
        doc = self.nlp(text)
        matches = self.matcher(doc)
        skills = set()
        
        for match_id, start, end in matches:
            if self.nlp.vocab.strings[match_id] == "SKILLS":
                skills.add(doc[start:end].text.lower())
        
        return list(skills)
    
    def extract_experience(self, text: str) -> int:
        """Extract years of experience from text"""
        doc = self.nlp(text)
        matches = self.matcher(doc)
        experience = 0
        
        for match_id, start, end in matches:
            if self.nlp.vocab.strings[match_id] == "EXPERIENCE":
                # Extract the number from the match
                span = doc[start:end]
                numbers = [token.text for token in span if token.like_num and token.text.isdigit()]
                if numbers:
                    experience = max(experience, int(numbers[0]))
        
        return experience
    
    def extract_email(self, text: str) -> str:
        """Extract email address from text"""
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = re.findall(email_pattern, text)
        return emails[0] if emails else ""
    
    def extract_education(self, text: str) -> List[str]:
        """Extract education information from text"""
        education_keywords = ['bachelor', 'master', 'phd', 'bs', 'ms', 'mba', 'btech', 'mtech', 
                             'degree', 'university', 'college', 'institute']
        doc = self.nlp(text)
        education = []
        
        for sent in doc.sents:
            sent_text = sent.text.lower()
            if any(keyword in sent_text for keyword in education_keywords):
                # Check if it's likely an education section
                if any(word in sent_text for word in ['degree', 'bachelor', 'master', 'phd', 'diploma']):
                    education.append(sent.text.strip())
        
        return education[:3]  # Return top 3 education entries
    
    def extract_name(self, text: str) -> str:
        """Extract candidate name from text"""
        doc = self.nlp(text)
        
        # Look for proper nouns at the beginning of the text
        for sent in doc.sents:
            for ent in sent.ents:
                if ent.label_ == "PERSON":
                    return ent.text
        
        # Fallback: use the first line as name
        lines = text.split('\n')
        if lines:
            return lines[0].strip()
        
        return "Unknown"
    
    def parse_resume(self, pdf_path: str) -> Dict[str, Any]:
        """Parse a resume PDF and extract structured information"""
        raw_text = self.extract_text_from_pdf(pdf_path)
        cleaned_text = self.clean_text(raw_text)
        
        return {
            'name': self.extract_name(cleaned_text),
            'raw_text': raw_text,
            'cleaned_text': cleaned_text,
            'skills': self.extract_skills(cleaned_text),
            'experience_years': self.extract_experience(cleaned_text),
            'email': self.extract_email(cleaned_text),
            'education': self.extract_education(cleaned_text),
            'file_name': os.path.basename(pdf_path)
        }


class TalentDatabase:
    """Manage the talent database with vector search capabilities"""
    
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = None
        self.resumes = []
        self.embeddings = None
        
    def add_resume(self, resume_data: Dict[str, Any]):
        """Add a resume to the database"""
        self.resumes.append(resume_data)
        
    def create_embeddings(self):
        """Create embeddings for all resumes in the database"""
        if not self.resumes:
            raise ValueError("No resumes to process")
            
        texts = [resume['cleaned_text'] for resume in self.resumes]
        self.embeddings = self.model.encode(texts)
        
        # Create FAISS index
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(self.embeddings.astype('float32'))
        
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search for resumes similar to the query"""
        if self.index is None or self.embeddings is None:
            raise ValueError("Database not initialized. Call create_embeddings() first.")
            
        query_embedding = self.model.encode([query])
        distances, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.resumes):
                results.append({
                    'resume': self.resumes[idx],
                    'score': float(1 / (1 + distances[0][i])),  # Convert distance to similarity score
                    'rank': i + 1
                })
        
        return results
    
    def save_database(self, path: str):
        """Save the database to a file"""
        data = {
            'resumes': self.resumes,
            'embeddings': self.embeddings.tolist() if self.embeddings is not None else None
        }
        with open(path, 'w') as f:
            json.dump(data, f)
    
    def load_database(self, path: str):
        """Load the database from a file"""
        with open(path, 'r') as f:
            data = json.load(f)
        self.resumes = data['resumes']
        if data['embeddings']:
            self.embeddings = np.array(data['embeddings'])
            self.create_embeddings()


class QueryProcessor:
    """Process natural language queries and extract search criteria"""
    
    def __init__(self):
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            raise Exception("Please install the spaCy model: python -m spacy download en_core_web_sm")
        
    def extract_skills_from_query(self, query: str) -> List[str]:
        """Extract skills mentioned in the query"""
        skill_keywords = [
            'python', 'java', 'javascript', 'c++', 'c#', 'sql', 'html', 'css', 'react',
            'angular', 'vue', 'node', 'express', 'django', 'flask', 'machine learning',
            'deep learning', 'data analysis', 'data science', 'project management',
            'software development', 'web development', 'cloud computing', 'devops',
            'aws', 'azure', 'google cloud', 'docker', 'kubernetes'
        ]
        
        found_skills = []
        query_lower = query.lower()
        for skill in skill_keywords:
            if skill in query_lower:
                found_skills.append(skill)
                
        return found_skills
    
    def extract_experience_from_query(self, query: str) -> int:
        """Extract experience requirement from query"""
        # Patterns like "5+ years", "3 years experience"
        patterns = [
            r'(\d+)\+?\s*years?',
            r'(\d+)\+?\s*years?\s*experience',
            r'experience\s*of\s*(\d+)\+?\s*years?',
            r'(\d+)\s*\+\s*years',
            r'min(?:imum)?\s*(\d+)\s*years'
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, query, re.IGNORECASE)
            if matches:
                return int(matches[0])
                
        return 0
    
    def extract_location_from_query(self, query: str) -> str:
        """Extract location from query"""
        # Simple location extraction
        location_keywords = ['remote', 'onsite', 'new york', 'san francisco', 'london', 
                            'chicago', 'austin', 'boston', 'seattle', 'los angeles']
        query_lower = query.lower()
        for location in location_keywords:
            if location in query_lower:
                return location
        return ""
    
    def extract_industry_from_query(self, query: str) -> str:
        """Extract industry from query"""
        industry_keywords = ['finance', 'healthcare', 'technology', 'education', 'manufacturing',
                            'banking', 'insurance', 'retail', 'ecommerce', 'startup']
        query_lower = query.lower()
        for industry in industry_keywords:
            if industry in query_lower:
                return industry
        return ""
    
    def parse_query(self, query: str) -> Dict[str, Any]:
        """Parse a natural language query and extract search criteria"""
        doc = self.nlp(query)
        
        return {
            'raw_query': query,
            'skills': self.extract_skills_from_query(query),
            'experience': self.extract_experience_from_query(query),
            'location': self.extract_location_from_query(query),
            'industry': self.extract_industry_from_query(query),
            'tokens': [token.text for token in doc]
        }


class TalentChatbot:
    """Chatbot interface for talent search"""
    
    def __init__(self, database: TalentDatabase):
        self.database = database
        self.query_processor = QueryProcessor()
        
    def process_query(self, query: str) -> Dict[str, Any]:
        """Process a natural language query and return matching candidates"""
        # Parse the query
        parsed_query = self.query_processor.parse_query(query)
        
        # Semantic search
        semantic_results = self.database.search(query, top_k=10)
        
        # Filter and rank based on specific criteria
        filtered_results = self._filter_results(semantic_results, parsed_query)
        
        return {
            'query_analysis': parsed_query,
            'results': filtered_results,
            'total_candidates': len(filtered_results)
        }
    
    def _filter_results(self, results: List[Dict[str, Any]], parsed_query: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Filter and rank results based on query criteria"""
        filtered = []
        
        for result in results:
            resume = result['resume']
            score = result['score']
            
            # Apply filters based on query analysis
            matches_criteria = True
            
            # Filter by skills
            if parsed_query['skills']:
                resume_skills = [s.lower() for s in resume['skills']]
                query_skills = [s.lower() for s in parsed_query['skills']]
                skill_match = any(skill in resume_skills for skill in query_skills)
                if not skill_match:
                    matches_criteria = False
            
            # Filter by experience
            if parsed_query['experience'] > 0:
                if resume['experience_years'] < parsed_query['experience']:
                    matches_criteria = False
            
            if matches_criteria:
                # Calculate enhanced score based on specific criteria matching
                enhanced_score = self._calculate_enhanced_score(resume, parsed_query, score)
                filtered.append({
                    'resume': resume,
                    'score': enhanced_score,
                    'rank': result['rank']
                })
        
        # Sort by enhanced score
        filtered.sort(key=lambda x: x['score'], reverse=True)
        return filtered
    
    def _calculate_enhanced_score(self, resume: Dict[str, Any], parsed_query: Dict[str, Any], base_score: float) -> float:
        """Calculate an enhanced relevance score based on query criteria"""
        enhanced_score = base_score
        
        # Boost for skill matches
        if parsed_query['skills']:
            resume_skills = [s.lower() for s in resume['skills']]
            matching_skills = [s for s in parsed_query['skills'] if s in resume_skills]
            skill_boost = len(matching_skills) * 0.1
            enhanced_score += skill_boost
        
        # Boost for exact experience match
        if parsed_query['experience'] > 0:
            if resume['experience_years'] >= parsed_query['experience']:
                exp_boost = 0.05 * (resume['experience_years'] - parsed_query['experience'] + 1)
                enhanced_score += exp_boost
        
        return min(enhanced_score, 1.0)  # Cap at 1.0
    
    def format_response(self, response: Dict[str, Any]) -> str:
        """Format the response for display"""
        output = f"Query Analysis: {response['query_analysis']}\n\n"
        output += f"Found {response['total_candidates']} matching candidates:\n\n"
        
        for i, result in enumerate(response['results'][:5]):  # Top 5 results
            resume = result['resume']
            output += f"#{i+1} - Score: {result['score']:.3f}\n"
            output += f"Name: {resume['name']}\n"
            output += f"Email: {resume['email']}\n"
            output += f"Experience: {resume['experience_years']} years\n"
            output += f"Skills: {', '.join(resume['skills'][:5])}\n"
            if resume['education']:
                output += f"Education: {resume['education'][0]}\n"
            output += "-" * 50 + "\n"
        
        return output


def create_sample_resumes(folder_path: str = "sample_resumes"):
    """Create sample resumes for testing"""
    import random
    from faker import Faker
    
    os.makedirs(folder_path, exist_ok=True)
    fake = Faker()
    
    skills_pool = [
        'Python', 'Java', 'JavaScript', 'SQL', 'HTML', 'CSS', 'React',
        'Machine Learning', 'Data Analysis', 'Project Management',
        'Docker', 'Kubernetes', 'AWS', 'Azure', 'TensorFlow', 'PyTorch'
    ]
    
    industries = ['Finance', 'Healthcare', 'Technology', 'Education', 'Manufacturing']
    
    for i in range(10):
        name = fake.name()
        experience = random.randint(1, 15)
        skills = random.sample(skills_pool, random.randint(3, 8))
        industry = random.choice(industries)
        
        resume_content = f"""
        RESUME
        
        {name}
        {fake.email()}
        {fake.phone_number()}
        {fake.city()}, {fake.state_abbr()}
        
        SUMMARY
        Experienced professional with {experience} years in the {industry} industry.
        Skilled in {', '.join(skills[:-1])} and {skills[-1]}.
        
        EXPERIENCE
        Senior Developer at {fake.company()} - {experience} years of experience
        Worked on various projects involving {random.choice(skills)} and {random.choice(skills)}.
        
        Previous roles:
        - Software Engineer at {fake.company()} - {experience-2} years
        - Junior Developer at {fake.company()} - {experience-5} years
        
        EDUCATION
        {fake.random_element(['Bachelor', 'Master'])} of Science in {fake.random_element(['Computer Science', 'Engineering', 'Mathematics'])}
        {fake.university()}
        
        Graduated: {fake.year()}
        
        SKILLS
        {', '.join(skills)}
        
        CERTIFICATIONS
        {fake.random_element(['AWS Certified', 'Google Cloud Certified', 'Microsoft Azure Certified'])}
        """
        
        with open(f'{folder_path}/resume_{i+1}.txt', 'w') as f:
            f.write(resume_content)
        
        print(f"Created sample resume {i+1}")


def process_resumes_folder(folder_path: str) -> TalentDatabase:
    """Process all resumes in a folder and return a populated database"""
    parser = ResumeParser()
    database = TalentDatabase()
    
    for filename in os.listdir(folder_path):
        if filename.endswith('.pdf') or filename.endswith('.txt'):
            pdf_path = os.path.join(folder_path, filename)
            print(f"Processing {filename}...")
            try:
                resume_data = parser.parse_resume(pdf_path)
                database.add_resume(resume_data)
            except Exception as e:
                print(f"Error processing {filename}: {e}")
    
    database.create_embeddings()
    return database


def main():
    """Main function to run the talent search system"""
    # Create sample resumes if they don't exist
    sample_folder = "sample_resumes"
    if not os.path.exists(sample_folder) or not os.listdir(sample_folder):
        print("Creating sample resumes...")
        create_sample_resumes(sample_folder)
    
    # Process resumes
    print("Processing resumes...")
    database = process_resumes_folder(sample_folder)
    
    # Initialize chatbot
    chatbot = TalentChatbot(database)
    
    # Example queries
    queries = [
        "Show me Python developers with 5+ years in finance",
        "Find candidates with machine learning experience",
        "Java developers with 3 years experience",
        "Senior developers with cloud experience",
        "Data scientists with Python and SQL skills"
    ]
    
    print("\n" + "="*60)
    print("TALENT SEARCH SYSTEM DEMO")
    print("="*60)
    
    for query in queries:
        print(f"\n{'='*60}")
        print(f"QUERY: {query}")
        print(f"{'='*60}")
        
        response = chatbot.process_query(query)
        formatted_response = chatbot.format_response(response)
        print(formatted_response)


def run_chatbot_interface():
    """Run a Streamlit chatbot interface"""
    import streamlit as st
    
    st.title("AI Talent Search System")
    st.write("Upload PDF resumes and search for candidates using natural language")
    
    # File upload
    uploaded_files = st.file_uploader("Upload PDF resumes", type="pdf", accept_multiple_files=True)
    
    if uploaded_files:
        # Save uploaded files
        os.makedirs("uploaded_resumes", exist_ok=True)
        for uploaded_file in uploaded_files:
            with open(os.path.join("uploaded_resumes", uploaded_file.name), "wb") as f:
                f.write(uploaded_file.getbuffer())
        
        # Process resumes
        with st.spinner("Processing resumes..."):
            database = process_resumes_folder("uploaded_resumes")
            chatbot = TalentChatbot(database)
        
        # Query input
        query = st.text_input("Enter your search query:", 
                             placeholder="e.g., 'Python developers with 5+ years experience'")
        
        if query:
            with st.spinner("Searching for candidates..."):
                response = chatbot.process_query(query)
            
            st.subheader(f"Found {response['total_candidates']} matching candidates")
            
            for i, result in enumerate(response['results'][:5]):  # Show top 5 results
                resume = result['resume']
                
                with st.expander(f"#{i+1} {resume['name']} (Score: {result['score']:.3f})"):
                    st.write(f"**Email:** {resume['email']}")
                    st.write(f"**Experience:** {resume['experience_years']} years")
                    st.write(f"**Skills:** {', '.join(resume['skills'])}")
                    
                    if resume['education']:
                        st.write("**Education:**")
                        for edu in resume['education']:
                            st.write(f"- {edu}")
                    
                    st.write("**Summary:**")
                    st.write(resume['cleaned_text'][:500] + "...")
    else:
        st.info("Please upload some PDF resumes to get started.")


if __name__ == "__main__":
    # Run the demo
    main()
    
    # Uncomment the line below to run the Streamlit interface instead
    # run_chatbot_interface()