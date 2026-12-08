# Coverage Is Not a Cure: Medicaid Expansion, Access to Care, and Heart Health in the American South

**Nana Yaw A. Osafo** · Capstone Project: Medicaid Expansion, Access to Care and Cardiovascular Disease (BRFSS 2023)

---

## The Problem: Who Is Left Out, and Why

Heart disease and stroke remain the leading causes of death in the United States, and their burden falls unevenly by income, race and place (Martin et al., 2025). The people at the center of this project are **low-income adults living in states that have not expanded Medicaid**, a population concentrated in the South and disproportionately made up of Black and Hispanic families.

Their disadvantage is the product of policy, not chance. The Affordable Care Act was designed to extend Medicaid to nearly all low-income adults. In *National Federation of Independent Business v. Sebelius* (2012), the Supreme Court made that expansion optional for each state. In 2023, twelve states had still declined (KFF, 2026). The result is a coverage map drawn by state politics: two adults with identical incomes and health needs can face entirely different access to care depending on which side of a state line they live on.

Expansion increased coverage and reduced cost-related barriers to care (Miller & Wherry, 2017), and a systematic review found consistent gains in access and affordability but more mixed evidence on health outcomes (Mazurenko et al., 2018). Insurance also shapes the management of cardiovascular risk: the gap in hypertension control between insured and uninsured adults widened over two decades (Egan et al., 2014). Counties in expansion states saw smaller increases in cardiovascular mortality than counties in non-expansion states (Khatana et al., 2019). Meanwhile, cardiovascular burden varies sharply across states and is heaviest in the South (Global Burden of Cardiovascular Diseases Collaboration, 2018), the same region where expansion has been refused most often.

The injustice, then, is layered: the communities with the **highest cardiovascular risk** are disproportionately the ones **least likely to have been offered coverage**.

## The Evidence: What My Analysis Shows

I analyzed the CDC's 2023 Behavioral Risk Factor Surveillance System (**425,106 adults**), using survey weights and age standardization so results describe the U.S. adult population.

**Expansion is strongly linked to access to care.** Adults in non-expansion states were nearly twice as likely to be uninsured (**12.4% vs 6.9%**) and more likely to skip a doctor because of cost (**14.5% vs 10.3%**). Design-based chi-square tests rejected the null hypothesis for both (p < 0.001), and the cost-barrier gap held after adjusting for demographics, health risks and Southern region (odds ratio 0.78).

**The burden falls hardest on the poorest.** Among adults earning under \$25,000, the uninsured gap between expansion and non-expansion states was **10.5 percentage points**, compared with just **2.1 points** for those earning \$100,000 or more, a gap **five times wider** at the bottom of the income ladder. In non-expansion states, **one in four** low-income adults had no health insurance. By race and ethnicity, **Hispanic adults** faced the largest coverage gap, at 8.6 points. These are the people expansion was designed to reach.

**Heart disease tells a different story.** At first glance, heart attack, coronary heart disease or stroke was more common in non-expansion states (9.6% vs 8.4%). But that difference **disappeared once Southern region was taken into account** (odds ratio 0.99, 95% CI 0.94 to 1.05). Heart disease clustered geographically (Moran's I = 0.53) in a nine-state Southern and Appalachian cluster that included **both** expansion and non-expansion states; the highest rate in the nation, 13.0%, was in West Virginia, an expansion state. My machine learning models (ROC-AUC 0.81) confirmed this: predictions were driven by age, diabetes, smoking and income, while expansion status contributed almost nothing.

**The reality check is sobering.** Expansion opens the door to care, but it has not, on its own, erased a regional heart disease burden rooted in decades of poverty, tobacco and underinvestment. Coverage is necessary, but it is not a cure.

## The Limits of My Data

Data carry the biases of how they were collected. BRFSS is a telephone survey, so it misses people without stable phone service, people experiencing homelessness, and those in prisons and nursing homes, all groups with high cardiovascular risk. Offered mainly in English and Spanish, it may undercount immigrant communities. Heart disease is self-reported, and uninsured adults are **less likely to have been diagnosed**, so the true burden in non-expansion states may be higher than the survey shows. People who died of heart disease cannot answer a survey at all. Income was missing for one in five respondents, two states were absent, and cross-sectional data cannot prove causation. Each of these gaps likely **understates** the disadvantage of the communities this project is about.

## Call to Action

The evidence points to four concrete steps.

1. **States that have not expanded Medicaid should expand it.** My results show the largest benefit would go to adults earning under \$25,000. Where state legislatures refuse, Congress should create a federal option that closes the coverage gap for low-income adults in those states.
2. **Pair coverage with targeted enrollment.** Hispanic adults showed the widest coverage gap. State health departments and community health centers should fund multilingual navigators and simplified enrollment so that eligibility becomes coverage.
3. **Invest in regional cardiovascular prevention.** Because heart disease clusters regardless of expansion status, state health agencies and the CDC should fund place-based prevention in the Southern and Appalachian cluster: community health workers, hypertension and diabetes control, and tobacco cessation.
4. **Fix the data that shape the decisions.** Surveillance should reach people without phones or stable housing, in more languages, and risk models should be audited for bias across income and race so missing data do not erase the communities most at risk.

## The Human Cost of Inaction

Behind every percentage is a person: a cashier in Mississippi who skips the doctor because she cannot afford the visit, a construction worker in Texas who learns about his blood pressure only in an emergency room. One in four low-income adults in non-expansion states lacks insurance today. Every year that coverage is withheld, preventable conditions go undiagnosed and untreated, and families absorb the cost in lost wages, medical debt and lost lives. Access to care should not depend on a state line.

---

## References

- Centers for Disease Control and Prevention. (2024). *Behavioral Risk Factor Surveillance System survey data and documentation, 2023*. U.S. Department of Health and Human Services.
- Egan, B. M., Li, J., Small, J., Nietert, P. J., & Sinopoli, A. (2014). The growing gap in hypertension control between insured and uninsured adults: National Health and Nutrition Examination Survey 1988 to 2010. *Hypertension, 64*(5), 997-1004. https://doi.org/10.1161/HYPERTENSIONAHA.114.04276
- Global Burden of Cardiovascular Diseases Collaboration. (2018). The burden of cardiovascular diseases among US states, 1990-2016. *JAMA Cardiology, 3*(5), 375-389. https://doi.org/10.1001/jamacardio.2018.0385
- KFF. (2026). *Status of state Medicaid expansion decisions*. Accessed September 25, 2026.
- Khatana, S. A. M., Bhatla, A., Nathan, A. S., Giri, J., Shen, C., Kazi, D. S., et al. (2019). Association of Medicaid expansion with cardiovascular mortality. *JAMA Cardiology, 4*(7), 671-679. https://doi.org/10.1001/jamacardio.2019.1651
- Martin, S. S., Aday, A. W., Allen, N. B., et al. (2025). 2025 heart disease and stroke statistics: A report of US and global data from the American Heart Association. *Circulation, 151*(8), e41-e660. https://doi.org/10.1161/CIR.0000000000001303
- Mazurenko, O., Balio, C. P., Agarwal, R., Carroll, A. E., & Menachemi, N. (2018). The effects of Medicaid expansion under the ACA: A systematic review. *Health Affairs, 37*(6), 944-950. https://doi.org/10.1377/hlthaff.2017.1491
- Miller, S., & Wherry, L. R. (2017). Health and access to care during the first 2 years of the ACA Medicaid expansions. *New England Journal of Medicine, 376*(10), 947-956. https://doi.org/10.1056/NEJMsa1612890
- *National Federation of Independent Business v. Sebelius*, 567 U.S. 519 (2012).

**Project code and analysis:** [github.com/nanayawosafo/medicaid-cvd-brfss2023](https://github.com/nanayawosafo/medicaid-cvd-brfss2023)
