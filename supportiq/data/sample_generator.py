"""Seeded generator for the SYNTHETIC SupportIQ demonstration dataset.

Everything here is invented. The tickets do not come from, and do not represent, any
real business or customer. Messages are assembled from hand-written phrase banks with
random tone, extra context (repeated contact, urgency), secondary topics, typos and
casing noise so that they are less uniform than pure templates.

Known consequences, documented in docs/data_dictionary.md:
* Text patterns are far more regular than real tickets, so a classifier will score
  higher here than on real data.
* Operational patterns (volumes, resolution times, routing accuracy, the November spike)
  are generator assumptions, so dashboard "insights" on this data reflect those
  assumptions, not real behaviour.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from supportiq.data.schema import CATEGORIES

# Share of tickets per category (deliberately imbalanced, like real queues).
CATEGORY_WEIGHTS = {
    "Delivery and Shipping": 0.22,
    "Payment and Billing": 0.18,
    "Refund and Returns": 0.15,
    "Technical Issues": 0.13,
    "Account and Login": 0.12,
    "Product Complaints": 0.10,
    "Subscription Issues": 0.06,
    "Other": 0.04,
}

# ------------------------------------------------------------- phrase banks
ISSUES: dict[str, list[list[str]]] = {
    "Payment and Billing": [
        ["I was charged twice for order {order}.",
         "My card shows two payments of {amount} for the same order.",
         "You billed me {amount} two times for one purchase."],
        ["My payment failed at checkout but the money was still deducted from my account.",
         "The transaction showed an error, yet {amount} was taken from my bank account.",
         "Payment didn't go through but my card was debited {amount}."],
        ["The invoice for order {order} shows {amount}, which is more than the price I saw.",
         "I was charged {amount} instead of the discounted price.",
         "The total on my bill doesn't match what was shown at checkout."],
        ["Can you send me a GST invoice for order {order}?",
         "I need an invoice for my last purchase for my company's records.",
         "Where can I download the invoice for order {order}?"],
        ["Do you accept UPI or only cards?",
         "I want to change the card I use for payments.",
         "Is cash on delivery available for orders above {amount}?"],
        ["My coupon code was accepted but the discount was not applied to the final amount.",
         "I applied a promo code but was still charged the full {amount}."],
        ["There is a charge of {amount} from your company that I don't recognise.",
         "I see a payment on my bank statement that I never made."],
    ],
    "Delivery and Shipping": [
        ["My order {order} was supposed to arrive {days} ago and it still hasn't come.",
         "It's been {days} and my package is still not delivered.",
         "The delivery date passed {days} ago and there is no sign of my parcel."],
        ["The tracking for order {order} hasn't updated in {days}.",
         "Tracking shows 'in transit' for {days} now with no movement.",
         "The tracking link you sent doesn't work."],
        ["Tracking says my order was delivered but I never received it.",
         "The app shows delivered, but nothing arrived at my door."],
        ["I need to change the delivery address for order {order}.",
         "Can I update the shipping address before my parcel is dispatched?",
         "I entered the wrong pincode for my order, please correct it."],
        ["How long does standard shipping take to my city?",
         "Do you offer express delivery?",
         "Can you deliver on the weekend?"],
        ["The courier was rude and refused to come to my floor.",
         "The delivery agent called and then never showed up.",
         "The courier marked my package as 'customer unavailable' but I was home all day."],
    ],
    "Refund and Returns": [
        ["I returned the {product} {days} ago and still haven't got my refund.",
         "My refund for order {order} was approved but the money hasn't reached my account.",
         "It's been {days} since you confirmed my refund and I've received nothing."],
        ["I'd like to return the {product} I bought, it's not what I expected.",
         "How do I return an item I ordered by mistake?",
         "I want to send back the {product}, I changed my mind."],
        ["What is your return policy for opened items?",
         "How many days do I have to return a product?",
         "Are sale items eligible for a refund?"],
        ["The return pickup for my {product} was scheduled {days} ago but nobody came.",
         "Return pickup keeps getting rescheduled."],
        ["I only received a partial refund of {amount} for my return.",
         "The refund amount is less than what I paid."],
        ["Can I exchange the {product} for a different size?",
         "I want to replace the {product} with a different colour."],
    ],
    "Technical Issues": [
        ["The mobile app crashes every time I open the {feature}.",
         "Your app keeps closing on my {device} after the latest update.",
         "The app freezes when I try to place an order."],
        ["I'm getting a 500 error on the {feature}.",
         "The website shows a blank page when I open the {feature}.",
         "Your site has been loading forever since this morning."],
        ["The checkout button doesn't respond when I click it.",
         "I can't add items to my cart, nothing happens.",
         "The page refreshes and empties my cart every time."],
        ["I'm not getting any order notifications on my {device}.",
         "Push notifications stopped working after the update.",
         "I'm receiving the same email notification ten times."],
        ["The app is extremely slow on my {device}.",
         "Search results take more than a minute to load."],
        ["The {feature} isn't working for me on my {device}.",
         "Image upload for reviews fails with an error."],
        ["Your website is down, I can't access anything.",
         "The whole app is not working for me, it just shows an error."],
    ],
    "Account and Login": [
        ["I forgot my password and the reset email never arrives.",
         "The password reset link says it has expired.",
         "I can't reset my password, the OTP doesn't come."],
        ["My account has been locked after too many login attempts.",
         "I'm locked out of my account and can't log in.",
         "It says my account is temporarily suspended."],
        ["I think my account has been hacked, someone changed my email.",
         "There are orders on my account that I didn't place.",
         "I got a login alert from a device I don't own."],
        ["How do I change the email address on my account?",
         "I need to update my phone number on my profile.",
         "I want to change the name on my account."],
        ["Please delete my account and all my data.",
         "How can I permanently close my account?"],
        ["I can't create an account, it says my email is already registered.",
         "The sign-up page won't accept my phone number.",
         "I never received the verification email after registering."],
        ["I changed phones and can't receive my two-factor code anymore."],
    ],
    "Product Complaints": [
        ["The {product} arrived damaged.",
         "The {product} I received is broken and the box was crushed.",
         "My {product} came with a cracked part."],
        ["I received the wrong item, I ordered a {product} but got something else.",
         "The colour of the {product} is completely different from the picture.",
         "You sent me the wrong size."],
        ["The {product} stopped working after {days}.",
         "The {product} makes a strange noise and overheats.",
         "The battery on my {product} drains within an hour."],
        ["The quality of the {product} is very poor for the price.",
         "The {product} looks cheap and nothing like the description.",
         "The stitching on the {product} came apart after one use."],
        ["The {product} box was missing the charger.",
         "Some parts are missing from the {product} package."],
        ["The {product} doesn't have the features listed on your website."],
    ],
    "Subscription Issues": [
        ["I want to cancel my {plan} subscription.",
         "How do I stop my {plan} membership from renewing?",
         "Please cancel my subscription before the next billing date."],
        ["My {plan} subscription renewed automatically and I was charged {amount} without warning.",
         "I cancelled my membership but was still charged for the renewal."],
        ["I'd like to upgrade my plan to {plan}.",
         "How can I downgrade my plan to Basic?",
         "Can I switch my {plan} plan to yearly billing?"],
        ["I paid for {plan} but I'm not getting free delivery.",
         "My {plan} benefits are not showing on my account.",
         "My membership shows as expired even though I renewed it."],
        ["My free trial ended earlier than promised.",
         "Will I be charged automatically after the free trial?"],
        ["Can I pause my subscription for two months?"],
    ],
    "Other": [
        ["What are your customer care working hours?",
         "Do you have a physical store in Bangalore?",
         "How do I become a seller on your platform?"],
        ["Just wanted to say your support team was really helpful last week.",
         "Great service, my order was perfect. Thank you!",
         "I love the new app design."],
        ["I'd like to discuss a business partnership with your company.",
         "Are you hiring for customer support roles?"],
        ["Can you tell me what personal data you store about me?",
         "I want to stop receiving marketing emails."],
        ["Can I add a gift message to my order?",
         "Do you sell gift cards?"],
        ["I want to speak to a human agent.",
         "How can I contact your customer support by phone?"],
    ],
}

SUBJECTS = {
    "Payment and Billing": ["Charged twice", "Payment problem", "Billing query", "Invoice request",
                            "Wrong amount charged", "Payment deducted"],
    "Delivery and Shipping": ["Where is my order?", "Delivery delayed", "Tracking not updating",
                              "Order not received", "Change delivery address", "Shipping question"],
    "Refund and Returns": ["Refund not received", "Return request", "Refund status",
                           "Return pickup", "Exchange request"],
    "Technical Issues": ["App crashing", "Website error", "Bug report", "Checkout not working",
                         "Notifications issue"],
    "Account and Login": ["Can't log in", "Password reset", "Account locked",
                          "Account security", "Update my details"],
    "Product Complaints": ["Damaged product", "Wrong item received", "Product defective",
                           "Poor quality", "Missing parts"],
    "Subscription Issues": ["Cancel subscription", "Membership renewal", "Plan change",
                            "Membership benefits"],
    "Other": ["General question", "Feedback", "Business enquiry", "Contact request"],
}
GENERIC_SUBJECTS = ["Need help", "Issue with my order", "Urgent", "Complaint", "Question",
                    "Support request", "Please help"]

OPENERS = {
    "polite": ["Hello,", "Hi team,", "Good morning,", "Hi, hope you're doing well.",
               "Dear support team,", ""],
    "neutral": ["Hi,", "Hello.", "", "Hey,", ""],
    "frustrated": ["This is really frustrating.", "I'm very disappointed.",
                   "Honestly, this is unacceptable.", "I am extremely unhappy with your service.",
                   "This is the worst experience I've had.", ""],
}
CLOSERS = {
    "polite": ["Thank you.", "Thanks in advance.", "Appreciate your help.",
               "Looking forward to your reply.", "Regards.", ""],
    "neutral": ["Thanks.", "Please advise.", "", "Let me know."],
    "frustrated": ["Fix this now.", "I expect a response immediately.",
                   "I want this resolved today or I will post a review.", "Very poor service.",
                   "Sort this out please.", ""],
}
REPEATED_CONTACT = ["I have already contacted support {n} times.",
                    "This is my {nth} email about this.",
                    "I raised a ticket last week but nobody replied.",
                    "Your chat agent promised to call me back but never did."]
URGENCY = ["Please treat this as urgent.", "I need this sorted today.", "Please help ASAP.",
           "This is urgent, I need it for an event tomorrow."]
ORDER_DETAIL = ["My order number is {order}.", "The order ID is {order}.",
                "Order reference: {order}."]
ORDER_CATEGORIES = {"Payment and Billing", "Delivery and Shipping", "Refund and Returns",
                    "Product Complaints"}

SLOTS = {
    "days": ["two days", "3 days", "four days", "a week", "10 days", "two weeks"],
    "product": ["wireless headphones", "running shoes", "coffee maker", "phone case",
                "desk lamp", "backpack", "smartwatch", "blender", "yoga mat",
                "bluetooth speaker", "kurta", "pressure cooker"],
    "plan": ["Plus", "Premium", "Gold", "Family"],
    "device": ["iPhone", "Android phone", "laptop", "tablet", "Windows PC", "Mac"],
    "feature": ["checkout page", "order history page", "search page", "wishlist",
                "product reviews section", "offers page"],
    "n": ["two", "three", "4"],
    "nth": ["second", "third", "fourth"],
}

CHANNEL_WEIGHTS = {"Email": 0.35, "Web Form": 0.25, "Chat": 0.25, "Social Media": 0.10,
                   "Phone": 0.05}
DEPARTMENT_FOR = {
    "Payment and Billing": "Billing", "Delivery and Shipping": "Logistics",
    "Refund and Returns": "Returns", "Technical Issues": "Tech Support",
    "Account and Login": "Accounts", "Product Complaints": "Quality",
    "Subscription Issues": "Memberships", "Other": "General",
}
ROUTING_ACCURACY = 0.80  # 20% of tickets are routed to a different team on purpose
TONE_WEIGHTS = {"polite": 0.40, "neutral": 0.35, "frustrated": 0.25}
# Median hours to resolve, per category (generator assumption).
MEDIAN_RESOLUTION_HOURS = {
    "Payment and Billing": 24, "Delivery and Shipping": 40, "Refund and Returns": 60,
    "Technical Issues": 30, "Account and Login": 10, "Product Complaints": 48,
    "Subscription Issues": 12, "Other": 6,
}


class _Gen:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def pick(self, items):
        return items[int(self.rng.integers(len(items)))]

    def weighted(self, weights: dict):
        keys = list(weights)
        p = np.array([weights[k] for k in keys], dtype=float)
        return keys[int(self.rng.choice(len(keys), p=p / p.sum()))]

    def chance(self, p: float) -> bool:
        return bool(self.rng.random() < p)

    def slot_values(self) -> dict:
        vals = {k: self.pick(v) for k, v in SLOTS.items()}
        vals["order"] = f"#{int(self.rng.integers(400000, 999999))}"
        if self.chance(0.6):
            vals["amount"] = f"₹{int(self.rng.integers(199, 15000)):,}"
        else:
            vals["amount"] = f"${self.rng.integers(5, 300)}.{int(self.rng.integers(0, 100)):02d}"
        return vals

    def typo(self, text: str) -> str:
        words = text.split(" ")
        candidates = [i for i, w in enumerate(words) if len(w) > 4 and w.isalpha()]
        for _ in range(min(2, len(candidates))):
            i = self.pick(candidates)
            w = words[i]
            j = int(self.rng.integers(1, len(w) - 2))
            words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
        return " ".join(words)

    def message(self, category: str) -> tuple[str, str]:
        tone = self.weighted(TONE_WEIGHTS)
        if category == "Other" and tone == "frustrated" and self.chance(0.6):
            tone = "polite"
        vals = self.slot_values()
        parts = [self.pick(OPENERS[tone])]
        parts.append(self.pick(self.pick(ISSUES[category])))
        if category in ORDER_CATEGORIES and "{order}" not in parts[-1] and self.chance(0.3):
            parts.append(self.pick(ORDER_DETAIL))
        if category != "Other" and self.chance(0.18):
            parts.append(self.pick(REPEATED_CONTACT))
        if category != "Other" and self.chance(0.15):
            parts.append(self.pick(URGENCY))
        if self.chance(0.10):  # secondary topic from another category
            other = self.pick([c for c in CATEGORIES if c != category])
            extra = self.pick(self.pick(ISSUES[other]))
            parts.append("Also, " + extra[0].lower() + extra[1:])
        parts.append(self.pick(CLOSERS[tone]))
        text = " ".join(p for p in parts if p).format(**vals)

        if self.chance(0.08):
            text = self.typo(text)
        if self.chance(0.07):
            text = text.lower()
        if self.chance(0.05):
            text = text.rstrip(".!?")
        return text, tone


def generate_tickets(n: int = 3000, seed: int = 42,
                     start: str = "2026-06-01", end: str = "2026-11-30",
                     reference_time: str = "2026-12-01 09:00") -> pd.DataFrame:
    """Return ``n`` synthetic tickets matching the SupportIQ CSV schema."""
    g = _Gen(seed)
    ref = pd.Timestamp(reference_time)

    # Daily volume weights: fewer tickets at weekends, a sale-season bump in mid/late November.
    days = pd.date_range(start, end, freq="D")
    w = np.where(days.day_of_week >= 5, 0.65, 1.0)
    w = w * np.where((days >= "2026-11-10") & (days <= "2026-11-25"), 1.8, 1.0)
    w = w / w.sum()

    customers = [f"CUST-{x:05d}" for x in g.rng.choice(90000, size=1200, replace=False) + 10000]
    other_depts = list(DEPARTMENT_FOR.values())

    rows = []
    for k in range(n):
        category = g.weighted(CATEGORY_WEIGHTS)
        message, _tone = g.message(category)

        day = days[int(g.rng.choice(len(days), p=w))]
        created = day + pd.Timedelta(hours=int(g.rng.integers(7, 24)),
                                     minutes=int(g.rng.integers(0, 60)),
                                     seconds=int(g.rng.integers(0, 60)))
        age_days = (ref - created).total_seconds() / 86400
        if age_days > 14:
            status_w = {"Resolved": .60, "Closed": .35, "Open": .02, "In Progress": .02,
                        "Pending Customer": .01}
        elif age_days > 3:
            status_w = {"Resolved": .45, "Closed": .15, "In Progress": .20,
                        "Pending Customer": .10, "Open": .10}
        else:
            status_w = {"Open": .50, "In Progress": .30, "Pending Customer": .10,
                        "Resolved": .10}
        status = g.weighted(status_w)

        resolved = None
        if status in ("Resolved", "Closed"):
            hours = float(g.rng.lognormal(np.log(MEDIAN_RESOLUTION_HOURS[category]), 0.8))
            resolved = created + pd.Timedelta(hours=max(hours, 0.25))
            if resolved > ref:  # cannot be resolved in the future
                status, resolved = "In Progress", None

        if g.chance(ROUTING_ACCURACY):
            department = DEPARTMENT_FOR[category]
        else:
            department = g.pick([d for d in other_depts if d != DEPARTMENT_FOR[category]])

        if g.chance(0.05):
            subject = ""
        elif g.chance(0.25):
            subject = g.pick(GENERIC_SUBJECTS)
        else:
            subject = g.pick(SUBJECTS[category])

        rows.append({
            "ticket_id": f"TKT-{100001 + k}",
            "customer_id": g.pick(customers),
            "subject": subject,
            "message": message,
            "channel": g.weighted(CHANNEL_WEIGHTS),
            "department": department,
            "created_at": created.strftime("%Y-%m-%d %H:%M:%S"),
            "status": status,
            "resolved_at": resolved.strftime("%Y-%m-%d %H:%M:%S") if resolved is not None else "",
            "category": category,
        })

    df = pd.DataFrame(rows)
    # Ticket IDs follow creation order, as in a real helpdesk.
    df = df.sort_values("created_at", kind="stable").reset_index(drop=True)
    df["ticket_id"] = [f"TKT-{100001 + i}" for i in range(len(df))]
    return df
