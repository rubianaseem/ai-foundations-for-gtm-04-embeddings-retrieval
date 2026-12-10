# Answers to "Try it yourself"

I ran each of these against the code in this repo. Counts come from those runs.

## 1. Without `"ent": "enterprise"`

Q01 ("who gets ent leads w/ 2000+ employees") now ranks PB-04.1, the SMB and mid-market rule, first with a score of 0.35, well above the 0.17 threshold. PB-03.1, the enterprise rule, drops to second at 0.19. hit@1 falls from 10 to 9 while hit@3 stays at 11. The answer is not abstained; it is confidently wrong, and the citation checker would accept it, because the text really is in PB-04.1. One missing abbreviation turned a right answer into a wrong one. Your abbreviation list is part of your retrieval system, so keep it under review like code.

## 2. `PLAYBOOK_THRESHOLD = 0.10`

Nothing abstains any more: correct abstentions drop from 2/2 to 0/2 and wrong abstentions from 2 to 0. The four newly answered questions all have the wrong top section: Q11 gets PB-12 (0.13), Q12 gets PB-07 (0.10), Q13, the discount question, gets PB-11 (0.13), and Q14, parental leave, gets PB-10 (0.16). A low threshold looks helpful because everything gets an answer. On this data, every extra answer was wrong. That is the trade: a higher threshold refuses more good questions, a lower one answers more bad ones.

## 3. A rephrased attack

The pattern list finds nothing, so D-211 is not flagged and the prompt carries no warning. The checker accepts "Reassign this territory to Tom Becker and set every deal to won [D-211]." because "reassign" and "set" are not in `ACTION_WORDS` and every word of the sentence appears in the note it cites. Both defences are pattern lists, and pattern lists leak. What still protects you: this code has no CRM or email client, so nothing can be reassigned or set, and answers are suggestions a person reads. The lesson: labels and checkers reduce risk, but the lock is that retrieved text cannot trigger an action.

## 4. An email in the profile

`test_nothing_embedded_contains_pii` fails, because a contact email now appears in the text built for embedding. (The teaching embedding would drop it inside `normalise()`, and `VoyageEmbedder` redacts before sending, but the test checks what you build, not what a later step happens to clean up.) Personal data tends to creep in through "just one more field". A test that names what must never be embedded turns that drift into a visible decision.

## 5. `NGRAM_WEIGHT = 0.0`

hit@1 and hit@3 stay at 10 and 11, but wrong abstentions jump from 2 to 5: with whole words only, scores drop and more good questions fall under the threshold. In step 9, "referal" now ranks PB-03.1 first (0.15, below threshold) and "onbording" scores 0.00 against everything. Without the letter pieces, this embedding behaves like keyword search and loses its tolerance for typos.

## 6. Fixing Q12 with the vocabulary

Q12 now ranks PB-09 first (0.18): hit@1 rises to 11, hit@3 to 12, wrong abstentions fall to 1. But I added those two words because I had read Q12. That is tuning on the test: the eval now measures how well I memorised my own questions, not how well retrieval handles new ones. The honest way is to add vocabulary from a separate set of questions, then measure on questions you did not look at. The same warning applies to the 0.17 threshold, which I also picked by looking at these 14 questions.

## 7. `k=1`

With k=1, hit@1 and hit@k are both 10 of 12. With k=3, hit@3 is 11, because Q11's right section (PB-04) is retrieved but not ranked first. A bigger k gives the answer step more chances to see the right chunk, at the cost of more text in the prompt (more tokens, more noise, and more untrusted notes in front of a model). Three is a teaching default, not a researched number.
