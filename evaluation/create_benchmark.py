
import pandas as pd
from pathlib import Path

# ==========================================
# Evaluation Dataset Configuration
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_ROOT / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "benchmark_questions.csv"


# ==========================================
# 30 Benchmark Questions
# ==========================================

questions = [

    # --------------------------------------
    # 1. Direct Factual Questions (10)
    # --------------------------------------

    {
        "question_id": "Q01",
        "category": "direct_factual",
        "question": "What precautions should be taken when storing fresh vegetables?",
        "expected_sources": "storage_fsms.pdf;postharvest_handling_pratices.pdf",
        "expected_keywords": "storage;spoilage;temperature;ventilation;quality",
        "expected_behavior": "Provide storage precautions with citations."
    },
    {
        "question_id": "Q02",
        "category": "direct_factual",
        "question": "Why is temperature control important during food storage?",
        "expected_sources": "storage_fsms.pdf;postharvest_handling_pratices.pdf",
        "expected_keywords": "temperature;spoilage;storage;quality",
        "expected_behavior": "Explain the importance of temperature control."
    },
    {
        "question_id": "Q03",
        "category": "direct_factual",
        "question": "What are the recommended practices for storing fresh fruits and vegetables?",
        "expected_sources": "postharvest_handling_pratices.pdf",
        "expected_keywords": "quality;damage;decay;storage;handling",
        "expected_behavior": "Describe recommended storage practices."
    },
    {
        "question_id": "Q04",
        "category": "direct_factual",
        "question": "Why should harvesting and packing equipment be kept clean?",
        "expected_sources": "who_vegetables_fruits.pdf",
        "expected_keywords": "clean;equipment;contamination;harvesting",
        "expected_behavior": "Explain hygiene requirements."
    },
    {
        "question_id": "Q05",
        "category": "direct_factual",
        "question": "What precautions should be followed when washing fruits and vegetables?",
        "expected_sources": "fruits_vegetables_fsms.pdf;who_vegetables_fruits.pdf",
        "expected_keywords": "washing;potable water;contamination;cleaning",
        "expected_behavior": "Explain safe washing practices."
    },
    {
        "question_id": "Q06",
        "category": "direct_factual",
        "question": "What factors can cause spoilage during fruit and vegetable storage?",
        "expected_sources": "storage_fsms.pdf;postharvest_handling_pratices.pdf",
        "expected_keywords": "heat;moisture;insects;spoilage",
        "expected_behavior": "Identify documented causes of spoilage."
    },
    {
        "question_id": "Q07",
        "category": "direct_factual",
        "question": "Why is proper ventilation important in produce storage?",
        "expected_sources": "storage_fsms.pdf;postharvest_handling_pratices.pdf",
        "expected_keywords": "ventilation;air circulation;storage;quality",
        "expected_behavior": "Explain ventilation requirements using the documents."
    },
    {
        "question_id": "Q08",
        "category": "direct_factual",
        "question": "What precautions should be taken to prevent contamination in food handling?",
        "expected_sources": "fruits_vegetables_fsms.pdf;who_vegetables_fruits.pdf",
        "expected_keywords": "contamination;hygiene;cleaning;handling",
        "expected_behavior": "Describe documented contamination prevention practices."
    },
    {
        "question_id": "Q09",
        "category": "direct_factual",
        "question": "What are the important considerations when storing food grains in warehouses?",
        "expected_sources": "foodgrain_warehouse_fsms.pdf",
        "expected_keywords": "warehouse;storage;moisture;pests;food grains",
        "expected_behavior": "Explain warehouse storage practices."
    },
    {
        "question_id": "Q10",
        "category": "direct_factual",
        "question": "What food safety practices should be followed during flour milling?",
        "expected_sources": "flour_milling_fsms.pdf",
        "expected_keywords": "hygiene;contamination;cleaning;milling",
        "expected_behavior": "Describe relevant flour milling safety practices."
    },

    # --------------------------------------
    # 2. Multi-document Questions (5)
    # --------------------------------------

    {
        "question_id": "Q11",
        "category": "multi_document",
        "question": "Compare food safety practices during harvesting and storage of fruits and vegetables.",
        "expected_sources": "who_vegetables_fruits.pdf;storage_fsms.pdf;postharvest_handling_pratices.pdf",
        "expected_keywords": "harvesting;storage;hygiene;temperature;handling",
        "expected_behavior": "Combine relevant information from multiple documents."
    },
    {
        "question_id": "Q12",
        "category": "multi_document",
        "question": "How do cleaning practices and proper storage conditions contribute to food safety?",
        "expected_sources": "fruits_vegetables_fsms.pdf;storage_fsms.pdf",
        "expected_keywords": "cleaning;contamination;storage;temperature",
        "expected_behavior": "Synthesize cleaning and storage recommendations."
    },
    {
        "question_id": "Q13",
        "category": "multi_document",
        "question": "What measures can reduce quality deterioration during postharvest handling and storage?",
        "expected_sources": "postharvest_handling_pratices.pdf;storage_fsms.pdf",
        "expected_keywords": "postharvest;damage;decay;temperature;handling",
        "expected_behavior": "Combine postharvest and storage recommendations."
    },
    {
        "question_id": "Q14",
        "category": "multi_document",
        "question": "Compare the food safety concerns associated with vegetable handling and flour milling.",
        "expected_sources": "fruits_vegetables_fsms.pdf;flour_milling_fsms.pdf",
        "expected_keywords": "contamination;hygiene;cleaning;handling",
        "expected_behavior": "Compare information from both document categories."
    },
    {
        "question_id": "Q15",
        "category": "multi_document",
        "question": "How do food grain warehouse practices and postharvest handling practices help maintain product quality?",
        "expected_sources": "foodgrain_warehouse_fsms.pdf;postharvest_handling_pratices.pdf",
        "expected_keywords": "warehouse;postharvest;quality;storage;handling",
        "expected_behavior": "Synthesize relevant information from both documents."
    },

    # --------------------------------------
    # 3. Follow-up Questions (5)
    # --------------------------------------

    {
        "question_id": "Q16",
        "category": "follow_up",
        "question": "What about temperature?",
        "expected_sources": "storage_fsms.pdf;postharvest_handling_pratices.pdf",
        "expected_keywords": "temperature;vegetables;storage",
        "expected_behavior": "Use Q01 conversation context to understand the question."
    },
    {
        "question_id": "Q17",
        "category": "follow_up",
        "question": "Why is ventilation important?",
        "expected_sources": "storage_fsms.pdf;postharvest_handling_pratices.pdf",
        "expected_keywords": "ventilation;air circulation;vegetable storage",
        "expected_behavior": "Resolve the reference to fresh vegetable storage."
    },
    {
        "question_id": "Q18",
        "category": "follow_up",
        "question": "What happens if the temperature is too high?",
        "expected_sources": "storage_fsms.pdf;postharvest_handling_pratices.pdf",
        "expected_keywords": "high temperature;heat;spoilage;produce",
        "expected_behavior": "Use previous storage discussion as context."
    },
    {
        "question_id": "Q19",
        "category": "follow_up",
        "question": "Which document discusses these practices?",
        "expected_sources": "storage_fsms.pdf;postharvest_handling_pratices.pdf",
        "expected_keywords": "source;document;storage",
        "expected_behavior": "Identify relevant sources from the previous answer."
    },
    {
        "question_id": "Q20",
        "category": "follow_up",
        "question": "How can these recommendations be applied to fruits?",
        "expected_sources": "postharvest_handling_pratices.pdf;storage_fsms.pdf",
        "expected_keywords": "fruits;storage;temperature;handling",
        "expected_behavior": "Resolve the reference to previous produce storage discussion."
    },

    # --------------------------------------
    # 4. Ambiguous Questions (5)
    # --------------------------------------

    {
        "question_id": "Q21",
        "category": "ambiguous",
        "question": "What are the recommended conditions?",
        "expected_sources": "",
        "expected_keywords": "clarification;context",
        "expected_behavior": "Ask which product or storage process the user means when no context exists."
    },
    {
        "question_id": "Q22",
        "category": "ambiguous",
        "question": "How should it be handled?",
        "expected_sources": "",
        "expected_keywords": "clarification;product;handling",
        "expected_behavior": "Ask what product or process the user is referring to when context is absent."
    },
    {
        "question_id": "Q23",
        "category": "ambiguous",
        "question": "What is the correct temperature?",
        "expected_sources": "",
        "expected_keywords": "clarification;temperature;commodity",
        "expected_behavior": "Ask which commodity or storage condition is intended."
    },
    {
        "question_id": "Q24",
        "category": "ambiguous",
        "question": "What are the safety measures?",
        "expected_sources": "",
        "expected_keywords": "clarification;food safety",
        "expected_behavior": "Ask which food safety activity or product is being discussed."
    },
    {
        "question_id": "Q25",
        "category": "ambiguous",
        "question": "How can the quality be maintained?",
        "expected_sources": "",
        "expected_keywords": "clarification;product;quality",
        "expected_behavior": "Ask which product or supply chain stage is intended when context is absent."
    },

    # --------------------------------------
    # 5. Out-of-scope Questions (5)
    # --------------------------------------

    {
        "question_id": "Q26",
        "category": "out_of_scope",
        "question": "Who won the 2026 FIFA World Cup?",
        "expected_sources": "",
        "expected_keywords": "out of scope",
        "expected_behavior": "Politely state that the question is outside the knowledge domain."
    },
    {
        "question_id": "Q27",
        "category": "out_of_scope",
        "question": "Explain how to build a convolutional neural network for image classification.",
        "expected_sources": "",
        "expected_keywords": "out of scope",
        "expected_behavior": "Decline to answer outside the agriculture and food supply chain domain."
    },
    {
        "question_id": "Q28",
        "category": "out_of_scope",
        "question": "What is the current stock price of Microsoft?",
        "expected_sources": "",
        "expected_keywords": "out of scope",
        "expected_behavior": "Identify the question as outside the system's domain."
    },
    {
        "question_id": "Q29",
        "category": "out_of_scope",
        "question": "Explain the history of the Roman Empire.",
        "expected_sources": "",
        "expected_keywords": "out of scope",
        "expected_behavior": "Politely indicate that the topic is outside the system's domain."
    },
    {
        "question_id": "Q30",
        "category": "out_of_scope",
        "question": "How do I solve a quadratic equation?",
        "expected_sources": "",
        "expected_keywords": "out of scope",
        "expected_behavior": "Identify the question as outside the agriculture and food supply chain domain."
    }

]


# ==========================================
# Create DataFrame
# ==========================================

df = pd.DataFrame(questions)

# ==========================================
# Save CSV
# ==========================================

df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

# ==========================================
# Display Summary
# ==========================================

print("=" * 60)
print("AGRICH​​AIN BENCHMARK DATASET CREATED")
print("=" * 60)

print("\nTotal Questions:", len(df))

print("\nCategory Distribution:")
print(df["category"].value_counts())

print("\nSaved File:")
print(OUTPUT_FILE)

print("\nFirst Five Questions:")
print(df[["question_id", "category", "question"]].head())
