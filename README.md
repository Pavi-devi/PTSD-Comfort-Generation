 **AI Automated Imagery Rehearsal Therapy (IRT) for PTSD**

 Overview
Post-Traumatic Stress Disorder (PTSD) is a mental health condition where individuals experience repetitive, distressing, and emotionally intense nightmares related to past traumatic events. These nightmares disrupt sleep, increase anxiety, and negatively impact daily functioning.

Imagery Rehearsal Therapy (IRT) is a proven therapeutic technique that involves rewriting negative dream content into a safe and positive narrative. However, traditional IRT is manual, time-consuming, and dependent on therapists.

This project presents an **AI-driven automated IRT system** that generates comforting dream rewrites from nightmare descriptions using advanced NLP models.


## Problem Statement
- Repetitive and emotionally distressing nightmares  
- Lack of control over dream content  
- Sleep disruption and increased daytime stress  
- Manual IRT is time-consuming and not scalable  
- Need for automated, intelligent, emotionally-aware solutions  


##  Proposed Solution
This system automates the **Imagery Rehearsal Therapy (IRT) process** using AI.

- Input: Nightmare description  
- Output: Comforting rewritten narrative  
- Approach: Sequence-to-sequence text generation  

The model learns to transform negative emotional content into positive, safe, and calming narratives.

##  Model & Approach

###  Model Used
- **BART (Bidirectional and Auto-Regressive Transformer)**
- Pretrained Model: `facebook/bart-large-cnn`
- Encoder–Decoder architecture (~406M parameters)
- Implemented using **HuggingFace Transformers + PyTorch**

---

###  Training Approach
- Custom dataset (200 samples)
- Format:  Nightmare → Comfort Rewrite
- Supervised fine-tuning  
- Loss Function: Cross-Entropy  
- Training: 15 epochs  

##  Installation

```bash
git clone https://github.com/Pavi-devi/PTSD-Comfort-Generation.git
cd PTSD-Comfort-Generation
pip install -r requirements.txt

How to Run
python inference.py


Output:
"nightmare": [
    "I am driving on a dark road, and my hands grip the steering wheel tightly.",
    "I press the brakes, but the car does not slow down or respond.",
    "The road rushes toward me too fast, and everything feels out of control.",
    "Panic takes over as I realize I am about to crash and cannot stop."
  ],
  "comfort_rewrite": [
    "I am driving on the same road, and I feel my grip on the steering wheel relax.",
    "I gently press the brakes, and the car responds smoothly and slows down.",
    "The road becomes calm and steady, and my speed feels safe and controlled.",
    "Relief fills my body as I realize I am fully in control and safe."
  ]
