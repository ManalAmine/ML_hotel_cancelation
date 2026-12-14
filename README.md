# Hotel Booking Cancellation Analysis

## Project Overview

This project analyzes hotel booking data to understand why customers cancel reservations and how hotel management can reduce cancellation-related revenue loss.

Although the project uses machine learning, the main business goal is not just to build a model. The goal is to support better business decisions by identifying high-risk bookings, understanding the strongest cancellation drivers, and recommending practical actions for hotel operations and revenue management.

## Business Problem

Hotel cancellations create several business problems:

- Lost revenue when rooms are canceled too late to resell.
- Poor demand forecasting because booked rooms may not turn into actual stays.
- Inefficient staffing and inventory planning.
- Risky overbooking decisions.
- Lower profitability during high-demand periods.

The business question behind this project is:

> How can a hotel identify bookings that are likely to be canceled and use that information to improve revenue planning and customer management?

## Business Analyst Framing

From a Business Analyst perspective, this project focuses on turning booking data into decision-making insights.

The analysis helps answer:

- Which customer or booking characteristics are linked to cancellations?
- Are some hotel types more exposed to cancellation risk?
- Does lead time affect cancellation behavior?
- Do deposit policies influence cancellation rates?
- Can cancellation risk be predicted early enough for the business to act?
- What operational recommendations can reduce the negative impact of cancellations?

## Stakeholders

The main stakeholders for this project are:

- **Hotel management:** wants to reduce revenue loss and improve occupancy.
- **Revenue management team:** needs better demand forecasting and pricing decisions.
- **Reservations team:** needs to identify risky bookings and follow up with customers.
- **Marketing team:** can target customer segments with different cancellation behavior.
- **Operations team:** needs more accurate planning for staffing, rooms, and services.

## Dataset

The dataset contains hotel booking records with information such as:

- Hotel type
- Cancellation status
- Lead time
- Arrival month
- Length of stay
- Number of guests
- Country
- Deposit type
- Booking changes
- Average daily rate
- Special requests
- Previous cancellation history

The target variable is:

- `is_canceled`: whether the booking was canceled or not.

## Analysis Process

The project followed a structured analytics process:

1. Loaded and inspected the hotel booking dataset.
2. Checked target distribution to understand cancellation balance.
3. Performed exploratory data analysis to compare cancellation patterns.
4. Treated missing values in columns such as `children` and `country`.
5. Handled suspicious values, such as zero-guest bookings and invalid ADR values.
6. Grouped rare country categories to reduce noise.
7. Encoded categorical variables for modeling.
8. Compared multiple classification models.
9. Selected the best-performing model.
10. Interpreted important cancellation drivers.
11. Converted the results into business recommendations.

## Key Business Insights

### 1. Deposit Type Is a Major Cancellation Driver

Deposit type was one of the strongest predictors of cancellation behavior. This suggests that payment policy has a direct relationship with booking reliability.

Business meaning:

Hotels should review deposit rules and cancellation policies, especially for customer groups or booking types with high cancellation risk.

### 2. Lead Time Matters

Bookings made far in advance can behave differently from short-notice bookings. Longer lead times often create more uncertainty because customers have more time to change plans.

Business meaning:

The hotel can monitor long-lead bookings more closely and send confirmation reminders before arrival.

### 3. Country and Customer Segment Matter

Customer country showed useful cancellation patterns after grouping rare countries. This does not mean country causes cancellations, but it can help identify customer segments with different booking behavior.

Business meaning:

Marketing and reservation teams can use customer segment behavior to design better follow-up strategies.

### 4. Hotel Type and Seasonality Affect Cancellation Patterns

Cancellation rates were compared across hotel type and arrival month. This helps identify whether cancellation risk changes by property type or season.

Business meaning:

Revenue managers can use this insight when planning pricing, staffing, and room availability during high-risk months.

### 5. Special Requests and Booking Changes Are Useful Signals

Features such as booking changes and special requests may indicate customer commitment or booking complexity.

Business meaning:

The reservations team can use these fields as part of a customer risk profile.

## Machine Learning Summary

Several classification models were compared:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine
- Naive Bayes

The final selected model was:

> **Random Forest**

Final test performance:

| Metric | Score |
|---|---:|
| Accuracy | 0.8594 |
| Precision | 0.8246 |
| Recall | 0.7885 |
| F1 Score | 0.8061 |
| ROC-AUC | 0.9334 |

Business interpretation:

The model is strong at separating bookings that are likely to cancel from bookings that are likely to stay. This means the hotel could use the model as a cancellation risk scoring tool.

## Business Recommendations

### 1. Create a Cancellation Risk Score

Use the model output to classify bookings into risk levels:

- Low risk
- Medium risk
- High risk

This would help the reservations and revenue teams prioritize follow-up actions.

### 2. Follow Up With High-Risk Bookings

For bookings predicted as high risk, the hotel can:

- Send confirmation emails or calls.
- Offer limited-time incentives to keep the booking.
- Request confirmation closer to arrival.
- Apply stricter cancellation terms where appropriate.

### 3. Adjust Deposit and Cancellation Policies

Since deposit type is highly important, management should review whether current deposit policies are reducing cancellations effectively.

Possible actions:

- Require deposits for high-risk segments.
- Offer flexible policies only for low-risk customers.
- Test different cancellation windows.

### 4. Improve Revenue Forecasting

Instead of treating all bookings as equally likely to arrive, the hotel can adjust expected occupancy based on cancellation probability.

This can improve:

- Room availability planning
- Overbooking strategy
- Pricing decisions
- Staff scheduling

### 5. Monitor Long Lead-Time Reservations

Bookings made far in advance should receive extra monitoring because they may carry more cancellation uncertainty.

The hotel can create automated reminders before arrival to confirm customer intent.

## How I Would Explain This in an Interview

I would explain the project like this:

> This was a hotel booking cancellation analysis project. I treated it as a business problem first, not only a machine learning problem. The business issue is that cancellations create revenue loss, inaccurate demand forecasts, and operational planning problems for hotels.
>
> I started by exploring the data to understand cancellation patterns across hotel type, deposit type, arrival month, lead time, customer country, and other booking characteristics. Then I cleaned the data, handled missing values, treated suspicious records, and prepared the data for analysis.
>
> After the exploratory analysis, I built and compared several classification models to predict whether a booking would be canceled. Random Forest performed best, with around 86% accuracy and 0.93 ROC-AUC on the test set.
>
> From a business point of view, the value of the model is that it can be used as an early warning system. The hotel could identify high-risk bookings before the arrival date and take action, such as sending reminders, changing deposit policies, improving overbooking decisions, and making better revenue forecasts.
>
> The main insight was that features like deposit type, country, and lead time were important cancellation indicators. My recommendation would be to turn the model output into a cancellation risk score that business teams can use in their daily workflow.

## Business Value

The business value of this project is that it helps hotels move from reactive cancellation handling to proactive cancellation management.

Instead of waiting for customers to cancel, the hotel can:

- Identify risky bookings earlier.
- Protect revenue.
- Improve occupancy forecasting.
- Reduce operational uncertainty.
- Make better pricing and overbooking decisions.

## Limitations

This project predicts cancellation risk, but it does not prove that one factor directly causes cancellation. For example, deposit type and country may be strong predictors, but further business testing would be needed before changing policies.

Also, the model should be monitored over time because customer behavior and hotel policies can change.

## Possible Next Steps

- Build a dashboard showing cancellation risk by hotel, month, country, and deposit type.
- Add financial impact analysis to estimate lost revenue from cancellations.
- Create a booking-level risk score for operations teams.
- Test different probability thresholds based on business cost.
- Deploy the model into a reservation workflow.

## Tools Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

