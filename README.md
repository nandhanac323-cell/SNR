import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
import re
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings("ignore")

class MedicalPrescriptionVerifier:
    def __init__(self):
        """Initialize the Medical Prescription Verification System"""
        print("Loading IBM Granite model...")
        self.tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-3.3-2b-instruct")
        self.model = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-3.3-2b-instruct")
        
        # Drug interaction database (simplified for demo)
        self.drug_interactions = {
            "warfarin": ["aspirin", "ibuprofen", "naproxen", "clopidogrel"],
            "aspirin": ["warfarin", "methotrexate", "lithium"],
            "metformin": ["alcohol", "contrast_dye"],
            "lisinopril": ["potassium", "lithium", "nsaids"],
            "atorvastatin": ["gemfibrozil", "cyclosporine", "niacin"],
            "amlodipine": ["simvastatin", "diltiazem"],
            "omeprazole": ["clopidogrel", "warfarin", "phenytoin"],
            "metoprolol": ["verapamil", "diltiazem"],
            "hydrochlorothiazide": ["lithium", "digoxin"],
            "prednisone": ["nsaids", "warfarin", "aspirin"]
        }
        
        # Age-specific dosage guidelines
        self.age_dosage_guidelines = {
            "pediatric": {"age_range": (0, 12), "factor": 0.5},
            "adolescent": {"age_range": (13, 17), "factor": 0.75},
            "adult": {"age_range": (18, 64), "factor": 1.0},
            "elderly": {"age_range": (65, 150), "factor": 0.8}
        }
        
        # Alternative medications database
        self.alternatives = {
            "aspirin": ["acetaminophen", "ibuprofen"],
            "ibuprofen": ["naproxen", "acetaminophen", "celecoxib"],
            "omeprazole": ["famotidine", "ranitidine"],
            "atorvastatin": ["rosuvastatin", "simvastatin"],
            "metformin": ["glipizide", "glyburide"],
            "lisinopril": ["losartan", "enalapril"],
            "amlodipine": ["nifedipine", "felodipine"],
            "metoprolol": ["atenolol", "propranolol"]
        }
        
        print("Medical Prescription Verification System initialized successfully!")

    def generate_response(self, prompt: str, max_tokens: int = 200) -> str:
        """Generate response using IBM Granite model"""
        messages = [{"role": "user", "content": prompt}]
        
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, 
                max_new_tokens=max_tokens,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        return response.strip()

    def extract_drug_info(self, prescription_text: str) -> List[Dict]:
        """Extract drug information using NLP with Granite model"""
        prompt = f"""
        Extract medication information from the following prescription text. 
        Return the information in this exact format for each medication:
        Drug: [name]
        Dosage: [amount and unit]
        Frequency: [how often]
        
        Prescription text: {prescription_text}
        
        Please extract all medications mentioned:
        """
        
        response = self.generate_response(prompt, max_tokens=300)
        
        # Parse the response to extract structured data
        drugs = []
        current_drug = {}
        
        lines = response.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith('Drug:'):
                if current_drug:
                    drugs.append(current_drug)
                current_drug = {'name': line.replace('Drug:', '').strip().lower()}
            elif line.startswith('Dosage:'):
                if current_drug:
                    current_drug['dosage'] = line.replace('Dosage:', '').strip()
            elif line.startswith('Frequency:'):
                if current_drug:
                    current_drug['frequency'] = line.replace('Frequency:', '').strip()
        
        if current_drug:
            drugs.append(current_drug)
        
        return drugs

    def check_drug_interactions(self, drugs: List[str]) -> List[Dict]:
        """Check for drug interactions"""
        interactions = []
        drugs_lower = [drug.lower().strip() for drug in drugs]
        
        for i, drug1 in enumerate(drugs_lower):
            for j, drug2 in enumerate(drugs_lower):
                if i < j:  # Avoid duplicate checks
                    if drug1 in self.drug_interactions:
                        if drug2 in self.drug_interactions[drug1]:
                            interactions.append({
                                'drug1': drug1,
                                'drug2': drug2,
                                'severity': 'High',
                                'description': f'Potential serious interaction between {drug1} and {drug2}'
                            })
        
        return interactions

    def get_age_specific_dosage(self, drug_name: str, age: int, current_dosage: str) -> Dict:
        """Get age-specific dosage recommendations"""
        # Determine age group
        age_group = "adult"
        factor = 1.0
        
        for group, info in self.age_dosage_guidelines.items():
            if info["age_range"][0] <= age <= info["age_range"][1]:
                age_group = group
                factor = info["factor"]
                break
        
        prompt = f"""
        Provide age-specific dosage recommendation for {drug_name} for a {age}-year-old patient.
        Current dosage: {current_dosage}
        Age group: {age_group}
        
        Consider safety and efficacy for this age group. Provide:
        1. Recommended dosage
        2. Safety considerations
        3. Monitoring requirements
        """
        
        recommendation = self.generate_response(prompt, max_tokens=200)
        
        return {
            'age_group': age_group,
            'factor': factor,
            'recommendation': recommendation,
            'current_dosage': current_dosage
        }

    def suggest_alternatives(self, drug_name: str, reason: str = "") -> List[str]:
        """Suggest alternative medications"""
        drug_lower = drug_name.lower().strip()
        
        alternatives = []
        if drug_lower in self.alternatives:
            alternatives = self.alternatives[drug_lower]
        
        # Use AI to suggest additional alternatives
        prompt = f"""
        Suggest 3 alternative medications for {drug_name}.
        Reason for alternative needed: {reason}
        
        Consider:
        1. Similar therapeutic effect
        2. Different mechanism of action
        3. Reduced side effects
        4. Better safety profile
        
        List alternatives with brief explanations:
        """
        
        ai_suggestions = self.generate_response(prompt, max_tokens=250)
        
        return {
            'database_alternatives': alternatives,
            'ai_suggestions': ai_suggestions
        }

    def comprehensive_analysis(self, prescription_text: str, patient_age: int) -> Dict:
        """Perform comprehensive prescription analysis"""
        # Extract drug information
        extracted_drugs = self.extract_drug_info(prescription_text)
        
        # Get drug names for interaction checking
        drug_names = [drug.get('name', '') for drug in extracted_drugs if drug.get('name')]
        
        # Check interactions
        interactions = self.check_drug_interactions(drug_names)
        
        # Age-specific recommendations
        age_recommendations = []
        for drug in extracted_drugs:
            if drug.get('name') and drug.get('dosage'):
                age_rec = self.get_age_specific_dosage(
                    drug['name'], 
                    patient_age, 
                    drug.get('dosage', 'Not specified')
                )
                age_recommendations.append({
                    'drug': drug['name'],
                    'recommendation': age_rec
                })
        
        # Alternative suggestions (if interactions found)
        alternatives = {}
        if interactions:
            for interaction in interactions:
                for drug in [interaction['drug1'], interaction['drug2']]:
                    if drug not in alternatives:
                        alternatives[drug] = self.suggest_alternatives(
                            drug, 
                            f"Drug interaction with {interaction['drug2'] if drug == interaction['drug1'] else interaction['drug1']}"
                        )
        
        return {
            'extracted_drugs': extracted_drugs,
            'interactions': interactions,
            'age_recommendations': age_recommendations,
            'alternatives': alternatives
        }

# Initialize the system
verifier = MedicalPrescriptionVerifier()

def format_analysis_output(analysis_result: Dict) -> str:
    """Format the analysis result for display"""
    output = []
    
    # Header
    output.append("🏥 MEDICAL PRESCRIPTION ANALYSIS REPORT")
    output.append("=" * 50)
    
    # Extracted Drugs
    output.append("\n📋 EXTRACTED MEDICATIONS:")
    if analysis_result['extracted_drugs']:
        for i, drug in enumerate(analysis_result['extracted_drugs'], 1):
            output.append(f"{i}. Drug: {drug.get('name', 'Unknown').title()}")
            output.append(f"   Dosage: {drug.get('dosage', 'Not specified')}")
            output.append(f"   Frequency: {drug.get('frequency', 'Not specified')}")
    else:
        output.append("No medications clearly identified.")
    
    # Drug Interactions
    output.append("\n⚠️  DRUG INTERACTIONS:")
    if analysis_result['interactions']:
        for interaction in analysis_result['interactions']:
            output.append(f"🚨 HIGH RISK: {interaction['drug1'].title()} ↔ {interaction['drug2'].title()}")
            output.append(f"   Description: {interaction['description']}")
    else:
        output.append("✅ No significant drug interactions detected.")
    
    # Age-Specific Recommendations
    output.append("\n👥 AGE-SPECIFIC DOSAGE RECOMMENDATIONS:")
    if analysis_result['age_recommendations']:
        for rec in analysis_result['age_recommendations']:
            output.append(f"\n💊 {rec['drug'].title()}:")
            output.append(f"   Age Group: {rec['recommendation']['age_group'].title()}")
            output.append(f"   Current Dosage: {rec['recommendation']['current_dosage']}")
            output.append(f"   Recommendation: {rec['recommendation']['recommendation']}")
    
    # Alternative Medications
    output.append("\n💡 ALTERNATIVE MEDICATION SUGGESTIONS:")
    if analysis_result['alternatives']:
        for drug, alt_info in analysis_result['alternatives'].items():
            output.append(f"\n🔄 Alternatives for {drug.title()}:")
            if alt_info['database_alternatives']:
                output.append(f"   Database suggestions: {', '.join(alt_info['database_alternatives'])}")
            output.append(f"   AI Analysis: {alt_info['ai_suggestions']}")
    else:
        output.append("No alternative medications needed.")
    
    output.append("\n" + "=" * 50)
    output.append("⚕️  This analysis is for informational purposes only.")
    output.append("Always consult with a healthcare professional.")
    
    return "\n".join(output)

def analyze_prescription(prescription_text: str, patient_age: int) -> str:
    """Main function to analyze prescription"""
    if not prescription_text.strip():
        return "❌ Please enter prescription text to analyze."
    
    if patient_age < 0 or patient_age > 120:
        return "❌ Please enter a valid patient age (0-120 years)."
    
    try:
        # Perform comprehensive analysis
        analysis = verifier.comprehensive_analysis(prescription_text, patient_age)
        
        # Format and return results
        return format_analysis_output(analysis)
    
    except Exception as e:
        return f"❌ Error during analysis: {str(e)}\nPlease try again with different input."

def extract_drugs_only(prescription_text: str) -> str:
    """Extract drug information only"""
    if not prescription_text.strip():
        return "❌ Please enter prescription text to extract drug information."
    
    try:
        drugs = verifier.extract_drug_info(prescription_text)
        
        if not drugs:
            return "❌ No medications could be extracted from the text."
        
        output = ["🔍 EXTRACTED DRUG INFORMATION:", "=" * 40]
        
        for i, drug in enumerate(drugs, 1):
            output.append(f"\n{i}. Medication: {drug.get('name', 'Unknown').title()}")
            output.append(f"   Dosage: {drug.get('dosage', 'Not specified')}")
            output.append(f"   Frequency: {drug.get('frequency', 'Not specified')}")
        
        return "\n".join(output)
    
    except Exception as e:
        return f"❌ Error extracting drug information: {str(e)}"

def check_interactions_only(drug_list: str) -> str:
    """Check drug interactions only"""
    if not drug_list.strip():
        return "❌ Please enter drug names to check interactions."
    
    try:
        # Parse drug list
        drugs = [drug.strip() for drug in drug_list.split(',') if drug.strip()]
        
        if len(drugs) < 2:
            return "❌ Please enter at least 2 drug names separated by commas."
        
        interactions = verifier.check_drug_interactions(drugs)
        
        output = ["🔍 DRUG INTERACTION CHECK:", "=" * 35]
        output.append(f"Checking interactions for: {', '.join([d.title() for d in drugs])}")
        
        if interactions:
            output.append(f"\n⚠️  Found {len(interactions)} potential interaction(s):")
            for interaction in interactions:
                output.append(f"\n🚨 {interaction['drug1'].title()} ↔ {interaction['drug2'].title()}")
                output.append(f"   Severity: {interaction['severity']}")
                output.append(f"   Description: {interaction['description']}")
        else:
            output.append("\n✅ No significant interactions detected between these medications.")
        
        return "\n".join(output)
    
    except Exception as e:
        return f"❌ Error checking interactions: {str(e)}"

# Create Gradio Interface
def create_interface():
    """Create the Gradio interface"""
    
    # Custom CSS for better styling
    custom_css = """
    .gradio-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .main-header {
        text-align: center;
        color: white;
        padding: 20px;
        margin-bottom: 20px;
        background: rgba(255, 255, 255, 0.1);
        border-radius: 15px;
        backdrop-filter: blur(10px);
    }
    .feature-box {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    """
    
    with gr.Blocks(css=custom_css, title="AI Medical Prescription Verifier") as interface:
        
        gr.HTML("""
        <div class="main-header">
            <h1>🏥 AI Medical Prescription Verification System</h1>
            <h3>Powered by IBM Granite Model & Advanced NLP</h3>
            <p>Comprehensive drug interaction detection, dosage recommendations, and alternative suggestions</p>
        </div>
        """)
        
        with gr.Tabs():
            
            # Tab 1: Comprehensive Analysis
            with gr.TabItem("🔍 Comprehensive Analysis"):
                gr.HTML('<div class="feature-box"><h3>Complete Prescription Analysis</h3><p>Upload or type prescription text for full analysis including drug extraction, interaction checking, age-specific dosage recommendations, and alternative suggestions.</p></div>')
                
                with gr.Row():
                    with gr.Column():
                        prescription_input = gr.Textbox(
                            label="Prescription Text",
                            placeholder="Enter prescription text here...\nExample: Take Aspirin 325mg twice daily, Lisinopril 10mg once daily, and Metformin 500mg three times daily with meals.",
                            lines=6
                        )
                        patient_age_input = gr.Number(
                            label="Patient Age",
                            value=35,
                            minimum=0,
                            maximum=120
                        )
                        analyze_btn = gr.Button("🔍 Analyze Prescription", variant="primary")
                    
                    with gr.Column():
                        analysis_output = gr.Textbox(
                            label="Analysis Results",
                            lines=20,
                            max_lines=25
                        )
                
                analyze_btn.click(
                    analyze_prescription,
                    inputs=[prescription_input, patient_age_input],
                    outputs=analysis_output
                )
            
            # Tab 2: Drug Information Extraction
            with gr.TabItem("💊 Drug Information Extraction"):
                gr.HTML('<div class="feature-box"><h3>NLP-Based Drug Extraction</h3><p>Extract structured drug information (name, dosage, frequency) from unstructured prescription text using advanced NLP.</p></div>')
                
                with gr.Row():
                    with gr.Column():
                        extract_input = gr.Textbox(
                            label="Prescription Text",
                            placeholder="Enter prescription text to extract drug information...",
                            lines=5
                        )
                        extract_btn = gr.Button("🔍 Extract Drug Info", variant="primary")
                    
                    with gr.Column():
                        extract_output = gr.Textbox(
                            label="Extracted Drug Information",
                            lines=10
                        )
                
                extract_btn.click(
                    extract_drugs_only,
                    inputs=extract_input,
                    outputs=extract_output
                )
            
            # Tab 3: Drug Interaction Checker
            with gr.TabItem("⚠️ Drug Interactions"):
                gr.HTML('<div class="feature-box"><h3>Drug Interaction Detection</h3><p>Check for potentially harmful interactions between multiple medications using our comprehensive drug database.</p></div>')
                
                with gr.Row():
                    with gr.Column():
                        interaction_input = gr.Textbox(
                            label="Drug List (comma-separated)",
                            placeholder="Enter drug names separated by commas...\nExample: aspirin, warfarin, ibuprofen",
                            lines=3
                        )
                        interaction_btn = gr.Button("⚠️ Check Interactions", variant="primary")
                    
                    with gr.Column():
                        interaction_output = gr.Textbox(
                            label="Interaction Analysis",
                            lines=10
                        )
                
                interaction_btn.click(
                    check_interactions_only,
                    inputs=interaction_input,
                    outputs=interaction_output
                )
            
            # Tab 4: About & Features
            with gr.TabItem("ℹ️ About & Features"):
                gr.HTML("""
                <div class="feature-box">
                    <h2>🎯 Key Features</h2>
                    
                    <h3>🔍 1. Drug Interaction Detection System</h3>
                    <p>• Detects harmful interactions between multiple drugs</p>
                    <p>• Uses integrated drug database with common interaction patterns</p>
                    <p>• Provides severity levels and detailed descriptions</p>
                    
                    <h3>👥 2. Age-Specific Dosage Recommendations</h3>
                    <p>• Recommends accurate dosages based on patient age</p>
                    <p>• Considers pediatric, adolescent, adult, and elderly populations</p>
                    <p>• Ensures age-appropriate treatment protocols</p>
                    
                    <h3>💡 3. Alternative Medication Suggestions</h3>
                    <p>• Suggests safer or equivalent drugs when needed</p>
                    <p>• Identifies alternatives for contraindications</p>
                    <p>• Considers patient profile and drug interactions</p>
                    
                    <h3>🤖 4. NLP-Based Drug Information Extraction</h3>
                    <p>• Extracts structured drug details from unstructured text</p>
                    <p>• Identifies drug names, dosages, and frequencies</p>
                    <p>• Uses IBM Granite model for advanced text processing</p>
                    
                    <h3>🎨 5. User-Friendly Interface</h3>
                    <p>• Clean, intuitive Gradio-based interface</p>
                    <p>• Real-time analysis and recommendations</p>
                    <p>• Comprehensive reporting with clear formatting</p>
                    
                    <hr>
                    
                    <h2>🔧 Technical Specifications</h2>
                    <p><strong>AI Model:</strong> IBM Granite 3.3-2B Instruct</p>
                    <p><strong>Framework:</strong> Hugging Face Transformers</p>
                    <p><strong>Interface:</strong> Gradio UI</p>
                    <p><strong>Language:</strong> Python</p>
                    
                    <hr>
                    
                    <h2>⚕️ Medical Disclaimer</h2>
                    <p style="color: #d73527; font-weight: bold;">
                    This system is for informational and educational purposes only. 
                    It should not be used as a substitute for professional medical advice, 
                    diagnosis, or treatment. Always consult with qualified healthcare 
                    professionals before making medical decisions.
                    </p>
                </div>
                """)
        
        # Footer
        gr.HTML("""
        <div style="text-align: center; padding: 20px; color: white; background: rgba(255, 255, 255, 0.1); border-radius: 10px; margin-top: 20px;">
            <p>🚀 AI Medical Prescription Verification System | Powered by IBM Granite & Hugging Face</p>
            <p>Built with ❤️ using Python, Transformers, and Gradio</p>
        </div>
        """)
    
    return interface

# Launch the application
if __name__ == "__main__":
    print("🏥 Starting AI Medical Prescription Verification System...")
    print("🔄 Loading IBM Granite model and initializing components...")
    
    # Create and launch the interface
    interface = create_interface()
    
    print("✅ System ready!")
    print("🌐 Launching Gradio interface...")
    
    interface.launch(
        share=True,
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True
    )
