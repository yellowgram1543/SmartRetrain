SmartRetrain Studio - test datasets (synthetic, made up for testing)
=====================================================================

1_loan_default/  (MAIN TEST - full loop: upload -> train -> approve -> deploy -> monitor -> retrain)
  loan_applications_jan_jun.csv  4,000 loan applications, Jan-Jun 2026. Target: defaulted (Yes/No)
  Studio auto-detects: application_id = ID, application_date = time column, defaulted = target.

  Steps:
   1. Datasets -> Upload -> loan_applications_jan_jun.csv -> keep suggestions -> positive class "Yes".
   2. Compare algorithms (or train Random Forest) -> approve the model -> create an endpoint.
   3. On the endpoint, upload the batch files one at a time, in order:
        batch_01_jul.csv            -> SKIP  (system healthy)
        batch_02_aug.csv            -> SKIP  (system healthy)
        batch_03_sep.csv            -> SKIP  (customers changed, but accuracy is fine = virtual drift, no money spent)
        batch_04_oct.csv            -> WAIT  (accuracy dropped - watch list, could be a one-off)
        batch_05_nov.csv            -> RETRAIN (drop confirmed two months in a row) -> new model passes the
                                       quality gate and becomes version 2
        batch_06_dec_unlabeled.csv  -> WAIT  (no "defaulted" answers yet, so nothing can be judged)
   What changed from October: a business-sector shock - business-loan customers (often with good credit)
   start defaulting, while low credit score stops being the main warning sign.

2_food_delivery/  (tests the "number -> Yes/No" target feature)
  food_delivery_orders.csv  3,000 orders. There is no Yes/No column: delivery_minutes is a number.
  In the target step choose "Make a Yes/No answer from a number":
      delivery_minutes  >  45   name it "late"     (about 36% of orders become Yes)
  Do NOT also tick delivery_minutes as a feature - Studio will refuse (it would copy the answer).

3_quick_small/  (fast sanity check, no date column)
  gym_members_churn.csv  800 members. Target: churned (Yes/No). Trains in about a second.

4_should_fail/  (these SHOULD show an error message)
  too_few_rows.csv        only 30 rows  -> "The CSV needs at least 50 rows..."
  three_class_target.csv  pick risk_level (Low/Medium/High) as target -> "must have exactly 2 classes"
