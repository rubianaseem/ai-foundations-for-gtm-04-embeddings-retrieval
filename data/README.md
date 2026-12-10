# Data (SYNTHETIC)

Everything here is SYNTHETIC and invented for teaching. No real people, companies, deals or mailboxes. Every email and domain uses the reserved `.example` domain, and phone numbers are made-up placeholders.

`sample_accounts.csv`: 10 inbound accounts shaped like a mixed HubSpot and Salesforce export. Messy on purpose:

- A-301 and A-302: the same company, "Acme Analytics Ltd" vs "ACME ANALYTICS LIMITED", email in UPPERCASE on one, "N/A" phone on the other
- A-303 and A-304: the same company with and without accents (Bélanger Logística SA vs Belanger Logistica), "ES" vs "Spain", blank industry, a phone number inside the note
- A-301: lead source typo ("webnair")
- A-305: "fin serv" abbreviation
- A-306: a student (should be disqualified by the playbook)
- A-307: "-" industry and "unknown" employees, a partner referral
- A-308: almost empty, only "N/A" in the notes (too little information to compare)
- A-309: an existing customer asking about expansion
- A-310: personal email from a trade show badge scan, "DE" country code

`sample_past_deals.csv`: 14 past deals with outcomes, close reasons and rep notes. D-204's note contains an email and a phone number (redacted before embedding). D-211's note contains an instruction aimed at an AI assistant (prompt injection). D-212 and D-213 have "N/A" and "unknown" placeholders. Industry is written several ways ("Software / SaaS", "software/saas", "Fin Serv").

`playbook.md`: a 12-section inbound lifecycle, routing and nurture playbook. It is not any real company's process. Section ids (PB-01 to PB-12) are what answers cite.

`eval_questions.csv`: 14 test questions I wrote by hand, each with the playbook section that should answer it, or ABSTAIN for the 2 the playbook does not cover. The `why_this_question` column says what each one tests. Author-written and small: useful to show the method, not to prove anything about real data.
