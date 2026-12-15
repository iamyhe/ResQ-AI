# Competition presentation corrections

This revision is based on ResQ_AI_YRM_Competition_Final.zip. No model, data, backend, network or academic evidence has been replaced.

- Mission Control restores the original compact layout, with the extended corpus counts and monthly series (57 months, 7,648,615 demand-eligible incidents). Supervisor attribution remains on Meet the Team. Accuracy and traffic metrics remain in model comparison, not on the home page.
- AI Prediction Lab opens with the contextual 45- and 53-feature model comparison and their actual 2026 confusion matrices. The original 2024–2025 five-model benchmark and six-feature inference are retained in an explicitly labelled expandable section.
- Integrated Scenario uses the existing decision-center API with real historical case inputs, contextual risk inference, extended LSTM forecast and constrained OR. The original manual scenario is retained in an expandable section. The deployment schematic shows calculated unit counts, not GPS positions or actual routes. Risk prediction remains independent of OR weights.
- CSS and JS are cache-busted. Start with START_COMPETITION.bat (port 8011) from this extracted folder. Close older servers before starting.

Evaluation is retrospective. No live dispatch, response-time guarantee, or operational validation is claimed. Local Windows and Railway deployment must still be tested.
