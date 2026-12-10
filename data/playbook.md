# Inbound lifecycle, routing and nurture playbook (SYNTHETIC)

This playbook is invented for teaching. It is not any real company's process. Section ids (PB-01 and so on) are what the lesson cites.

## PB-01 Lifecycle stages
Rule: every new inbound record starts as a lead; it becomes a marketing qualified lead (MQL) only when it meets the scoring rule in PB-02, and a sales qualified lead (SQL) only after a rep accepts it.
Subscribers who only signed up for the newsletter stay subscribers. Do not skip stages by hand to make a dashboard look better.

## PB-02 Lead scoring and the MQL threshold
Rule: a lead becomes an MQL at a score of 60 or more; a demo request scores 60 on its own, a webinar attendance scores 20 and a content download scores 10.
Scores from personal email domains are capped at 40 until a work email is confirmed. Reset the score to zero when a lead is disqualified.

## PB-03 Routing enterprise inbound
Rule: accounts with 1,000 or more employees route to the enterprise account executive (AE) team, who must make first contact within one business day (SLA-1).
If the account already has an owner in the CRM, route to that owner instead of the team queue. Enterprise accounts are never put in the SDR round robin.

## PB-04 Routing SMB and mid-market inbound
Rule: accounts under 1,000 employees route to the SDR pod by round robin, with first contact within two business days (SLA-2).
Mid-market accounts (200 to 999 employees) that request a demo skip the nurture and go straight to the SDR pod. Accounts under 200 employees without a demo request go to the PB-06 or PB-05 nurture first.

## PB-05 Webinar and event follow-up nurture
Rule: webinar and event attendees get a three-email follow-up sequence over ten days, starting with the recording, then a related case study, then an invitation to book a call.
No-shows get the recording only. Do not enrol anyone who has no marketing consent (see PB-08).

Event leads imported from a badge scan or a partner list need a consent check and a duplicate check before the sequence starts. Badge scans often carry a personal email or a typo in the company name.

## PB-06 Free trial and product sign-up onboarding
Rule: new trial sign-ups get the onboarding nurture: a welcome email on day 0, a setup checklist on day 2 and a usage tips email on day 5; product usage, not email clicks, decides when sales reaches out.
A trial account that invites three or more teammates is flagged as a product qualified lead (PQL) and routed by size using PB-03 or PB-04.

## PB-07 Existing customers and open opportunities
Rule: never enrol an existing customer, or a contact on an open opportunity, in a prospect nurture; notify the account owner instead.
Expansion interest from a customer goes to the account manager, not the SDR pod.

## PB-08 Consent before marketing email
Rule: send marketing email only to contacts with recorded opt-in consent; with no consent recorded, sales may still reply one to one to the person's own request, but nothing is added to a nurture.
Opt-outs are permanent until the person opts back in themselves. Consent is recorded per contact, not per company.

## PB-09 Disqualified inbound: students, job seekers and competitors
Rule: students, job seekers and known competitors are disqualified, excluded from nurture and scoring, and never routed to sales.
Job seekers are pointed to the careers page. Competitor sign-ups are logged for the marketing team to review.

## PB-10 Partner and agency referrals
Rule: leads referred by a partner or agency route to the partner manager, keep the partner as the lead source, and are not sent to the SDR round robin.
The partner manager confirms within two business days whether the referral is registered.

## PB-11 Re-engaging closed-lost accounts
Rule: closed-lost accounts can re-enter nurture 90 days after the close date, unless the loss reason was "no budget this year", in which case wait until the next financial year.
Re-engagement starts with the loss reason: send content that answers it, not a generic newsletter.

## PB-12 Data hygiene before routing
Rule: records with a blank or placeholder industry, or no employee count, go to the enrichment queue before routing; never guess the industry from the company name.
Placeholders such as "N/A", "unknown" and "-" count as blank. Merge obvious duplicates only after a person confirms them.
