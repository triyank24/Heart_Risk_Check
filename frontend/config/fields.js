/**
 * Single source of truth for the 7 everyday health questions in HeartCheck AI.
 *
 * Adding, editing, or removing a field here automatically updates the form UI,
 * client-side validation, Reset behavior, and "Use a sample person" filler.
 *
 * Each field includes:
 * - name: API JSON key
 * - label: Everyday question label
 * - type: "number" | "radio" | "select"
 * - options: Array of { value, label, medicalLabel? } for categorical fields, or null
 * - range: { min, max, step, integerOnly } for numeric fields, or null
 * - unit: Display unit for numeric fields (or null)
 * - placeholder: Input placeholder text (or null)
 * - plainHint: Plain-English tip on where to find the answer
 * - medicalTerm: Clinical column/term displayed in subtle grey text
 * - sampleValue: Example input value used by the "Use a sample person" button
 */
(function (global) {
  "use strict";

  const FIELDS_CONFIG = [
    {
      name: "age",
      label: "How old are you?",
      type: "number",
      options: null,
      range: { min: 1, max: 120, step: 1, integerOnly: true },
      unit: "years",
      placeholder: "e.g., 54",
      plainHint: "Enter your age in whole years (between 1 and 120).",
      medicalTerm: "age (years, 1–120)",
      sampleValue: 54,
    },
    {
      name: "sex",
      label: "What is your biological sex?",
      type: "radio",
      options: [
        { value: "female", label: "Female" },
        { value: "male", label: "Male" },
      ],
      range: null,
      unit: null,
      placeholder: null,
      plainHint: "Biological sex affects baseline cardiovascular risk patterns across age groups.",
      medicalTerm: "sex (Female / Male)",
      sampleValue: "male",
    },
    {
      name: "cp",
      label: "What kind of chest pain or discomfort do you feel?",
      type: "radio",
      options: [
        {
          value: "typical",
          label: "Pressure or tightness when I exert myself, eased by rest",
          medicalLabel: "Typical angina",
        },
        {
          value: "atypical",
          label: "Chest pain with no clear pattern",
          medicalLabel: "Atypical angina",
        },
        {
          value: "non_anginal",
          label: "Sharp pain that seems to come from muscles or the stomach",
          medicalLabel: "Non-anginal pain",
        },
        {
          value: "asymptomatic",
          label: "I don't get chest pain",
          medicalLabel: "Asymptomatic",
        },
      ],
      range: null,
      unit: null,
      placeholder: null,
      plainHint: "Choose the description closest to what you experience in daily life.",
      medicalTerm: "cp (chest pain type)",
      sampleValue: "typical",
    },
    {
      name: "exang",
      label: "Do you get chest pain during physical exercise?",
      type: "radio",
      options: [
        { value: "no", label: "No" },
        { value: "yes", label: "Yes" },
      ],
      range: null,
      unit: null,
      placeholder: null,
      plainHint: "For example, discomfort triggered by brisk walking, climbing stairs, or carrying groceries.",
      medicalTerm: "exang (exercise-induced angina: No / Yes)",
      sampleValue: "yes",
    },
    {
      name: "trestbps",
      label: "What is your resting blood pressure (top number)?",
      type: "number",
      options: null,
      range: { min: 70, max: 250, step: 1, integerOnly: false },
      unit: "mm Hg",
      placeholder: "e.g., 138",
      plainHint: "Look at the top number (systolic) on a home cuff or clinic reading, such as 138 in 138/85.",
      medicalTerm: "trestbps (resting systolic blood pressure, 70–250 mm Hg)",
      sampleValue: 142,
    },
    {
      name: "chol",
      label: "What is your total cholesterol level?",
      type: "number",
      options: null,
      range: { min: 100, max: 600, step: 1, integerOnly: false },
      unit: "mg/dl",
      placeholder: "e.g., 240",
      plainHint: "Found on a blood lipid panel or routine health checkup report (usually 150–250 mg/dl).",
      medicalTerm: "chol (serum total cholesterol, 100–600 mg/dl)",
      sampleValue: 248,
    },
    {
      name: "fbs",
      label: "Is your fasting blood sugar above 120 mg/dl?",
      type: "radio",
      options: [
        { value: "no", label: "No (120 mg/dl or lower)" },
        { value: "yes", label: "Yes (above 120 mg/dl)" },
      ],
      range: null,
      unit: null,
      placeholder: null,
      plainHint: "Measured after fasting for at least 8 hours (often listed on a fasting glucose or diabetes test).",
      medicalTerm: "fbs (fasting blood sugar > 120 mg/dl: No / Yes)",
      sampleValue: "no",
    },
  ];

  const MODELS_CONFIG = {
    logistic_regression: {
      id: "logistic_regression",
      label: "Logistic Regression",
      shortDesc: "Linear probability model — weighs each answer directly.",
    },
    decision_tree: {
      id: "decision_tree",
      label: "Decision Tree",
      shortDesc: "Rule-based tree — follows step-by-step threshold splits.",
    },
  };

  global.HeartCheck = global.HeartCheck || {};
  global.HeartCheck.FIELDS_CONFIG = FIELDS_CONFIG;
  global.HeartCheck.MODELS_CONFIG = MODELS_CONFIG;
})(window);
