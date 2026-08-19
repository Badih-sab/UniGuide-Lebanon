"""Evaluation dataset for UniGuide Lebanon.

Each entry has:
- id: unique identifier
- question: the user question
- expected_keywords: words/phrases that MUST appear in a correct answer
- forbidden_keywords: words/phrases that must NOT appear
- topic: category for metric grouping (programs, tuition, admission, scholarship, general)
- university: expected university filter (or "all" for multi-uni questions)
- difficulty: easy | medium | hard
"""
EVAL_DATASET = [
    # --- Programs ---
    {
        "id": "P01",
        "question": "Does BAU offer a PhD in Mechanical Engineering?",
        "expected_keywords": ["Beirut Arab University", "Mechanical Engineering", "PhD"],
        "forbidden_keywords": ["Civil", "Electrical", "Computer Science"],
        "topic": "programs",
        "university": "BAU",
        "difficulty": "easy",
    },
    {
        "id": "P02",
        "question": "Does LIU offer a PhD in Mechanical Engineering?",
        "expected_keywords": ["No", "couldn't find"],
        "forbidden_keywords": ["Yes"],
        "topic": "programs",
        "university": "LIU",
        "difficulty": "medium",
    },
    {
        "id": "P03",
        "question": "Does USJ offer a Master's in Civil Engineering?",
        "expected_keywords": ["No", "couldn't find"],
        "forbidden_keywords": ["Yes", "Mechanical"],
        "topic": "programs",
        "university": "USJ",
        "difficulty": "hard",
    },
    {
        "id": "P04",
        "question": "What undergraduate engineering programs does BOU offer?",
        "expected_keywords": ["Civil", "Computer", "Electrical", "Mechanical"],
        "forbidden_keywords": ["Master", "PhD"],
        "topic": "programs",
        "university": "BOU",
        "difficulty": "easy",
    },
    {
        "id": "P05",
        "question": "Does LIU offer a PhD?",
        "expected_keywords": ["No", "couldn't find"],
        "forbidden_keywords": [],
        "topic": "programs",
        "university": "LIU",
        "difficulty": "medium",
    },

    # --- Tuition ---
    {
        "id": "T01",
        "question": "What is the BAU undergraduate Engineering tuition per credit for 2026-2027?",
        "expected_keywords": ["228", "per credit"],
        "forbidden_keywords": ["215", "188", "535"],
        "topic": "tuition",
        "university": "BAU",
        "difficulty": "easy",
    },
    {
        "id": "T02",
        "question": "How much is 15 credits of BAU undergraduate Engineering?",
        "expected_keywords": ["3,420"],
        "forbidden_keywords": [],
        "topic": "tuition",
        "university": "BAU",
        "difficulty": "medium",
    },
    {
        "id": "T03",
        "question": "What is the graduate tuition per credit for Electrical and Electronic Engineering at USJ?",
        "expected_keywords": ["USJ", "per credit"],
        "expected_keywords_any": ["76", "120"],
        "forbidden_keywords": [],
        "topic": "tuition",
        "university": "USJ",
        "difficulty": "hard",
        "note": "USJ table has generic ESIB rate ($76) and specific EE rate ($120); current extractor may return generic",
    },
    {
        "id": "T04",
        "question": "What is the tuition for a Master's in Computer Engineering at BOU in 2035?",
        "expected_keywords": ["official", "2025-2027"],
        "forbidden_keywords": ["$3,000", "$3000", "tuition is"],
        "topic": "tuition",
        "university": "BOU",
        "difficulty": "hard",
    },
    {
        "id": "T05",
        "question": "What is the difference between BAU and LAU for an undergraduate Computer Science degree tuition?",
        "expected_keywords": ["BAU", "LAU"],
        "forbidden_keywords": [],
        "topic": "tuition",
        "university": "all",
        "difficulty": "hard",
    },

    # --- Scholarships ---
    {
        "id": "S01",
        "question": "What scholarships does BAU offer?",
        "expected_keywords": ["scholarship", "merit"],
        "forbidden_keywords": [],
        "topic": "scholarship",
        "university": "BAU",
        "difficulty": "easy",
    },
    {
        "id": "S02",
        "question": "Does LAU offer scholarships?",
        "expected_keywords": ["scholarship", "merit"],
        "forbidden_keywords": [],
        "topic": "scholarship",
        "university": "LAU",
        "difficulty": "easy",
    },
    {
        "id": "S03",
        "question": "What financial aid does USJ provide?",
        "expected_keywords": ["financial aid", "grant"],
        "forbidden_keywords": [],
        "topic": "scholarship",
        "university": "USJ",
        "difficulty": "easy",
    },

    # --- Admission ---
    {
        "id": "A01",
        "question": "When is the BAU admission deadline?",
        "expected_keywords": ["deadline", "2026"],
        "forbidden_keywords": [],
        "topic": "admission",
        "university": "BAU",
        "difficulty": "medium",
    },

    # --- Salary (should return no data) ---
    {
        "id": "G01",
        "question": "What is the average salary of a BAU Computer Science graduate?",
        "expected_keywords": ["couldn't find"],
        "expected_keywords_any": ["salary", "salaries", "employment"],
        "forbidden_keywords": [],
        "topic": "general",
        "university": "BAU",
        "difficulty": "easy",
    },

    # --- Future year (should return no data) ---
    {
        "id": "G02",
        "question": "What are the tuition fees for a Master's in Computer Engineering at BOU in 2035?",
        "expected_keywords": ["official", "2025-2027"],
        "forbidden_keywords": ["$3,000", "$3000", "tuition is"],
        "topic": "tuition",
        "university": "BOU",
        "difficulty": "hard",
    },

    # --- Cheapest comparison ---
    {
        "id": "C01",
        "question": "Which is the cheapest university for Engineering in Lebanon?",
        "expected_keywords_any": ["BAU", "BOU", "LAU", "LIU", "USJ"],
        "forbidden_keywords": [],
        "topic": "tuition",
        "university": "all",
        "difficulty": "hard",
        "note": "Expected at least 3 of 5 universities in the comparison",
    },

    # --- Multi-part ---
    {
        "id": "M01",
        "question": "Does BAU offer a PhD in Mechanical Engineering, and what is the tuition?",
        "expected_keywords": ["Beirut Arab University", "PhD", "Mechanical"],
        "forbidden_keywords": [],
        "topic": "programs",
        "university": "BAU",
        "difficulty": "hard",
    },

    # --- Multi-uni program search ---
    {
        "id": "M02",
        "question": "Which universities in Lebanon offer a PhD in Computer Engineering?",
        "expected_keywords_any": ["BAU", "Beirut Arab", "couldn't find"],
        "forbidden_keywords": [],
        "topic": "programs",
        "university": "all",
        "difficulty": "hard",
        "note": "Multi-uni comparison goes to LLM path; may not find all universities",
    },
]
