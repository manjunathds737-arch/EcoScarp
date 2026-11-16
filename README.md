# ♻️ EcoScrap — AI-Based E-Waste and Scrap Management System

A full-stack, enterprise-grade web application built to connect e-waste sellers, scrap collectors, and certified buyers through intelligent AI classification, transparent pricing, competitive bidding, and doorstep logistics.

Developed as a **Bachelor of Engineering (BE) 5th-Semester Information Science and Engineering Mini-Project**.

---

## 🌟 Key Highlights & Capabilities

- **Role-Based Portals:** Dedicated, secure dashboards tailored for **Sellers**, **Buyers**, and **System Administrators**.
- **Universal AI Computer Vision Engine:** Local, high-performance deep learning model (**ONNX MobileNetV2**) capable of identifying **100+ material classes** across 7 hierarchical categories (not restricted to 10 predefined items).
- **Mixed-Waste & Multi-Object Detection:** Spatial region patch scanning recognizing distinct scrap items in piles with cropped thumbnail previews.
- **Hierarchical Classification (6 Levels):** Main Category, Subcategory, Item, Material, Recycling Classification, and Recommended Action.
- **8 Scrap & Recycling Handling Decisions:** Reusable, Repairable, Electronic Waste, Recyclable Scrap, Recoverable Material, Non-Recyclable Waste, Special Handling Required, and Unknown / Needs Manual Verification.
- **Transparent Price Estimator:** Live valuation engine calculating fair market scrap rates based on item type, condition grade (*Good*, *Fair*, *Poor*), and weight in kilograms.
- **Dynamic Bidding & Transactions:** Interactive marketplace where verified buyers submit competitive offers, sellers review/accept bids, and automated transaction records are generated.
- **Doorstep Logistics Management:** Integrated pickup scheduling and status tracking (*Not Scheduled*, *Scheduled*, *Collected*, *Delivered*).
- **In-App Real-Time Notifications:** Notification feed alerting users to new bids, bid acceptances/rejections, and pickup progress.
- **Database Architecture:** Built on relational MySQL with strictly parameterized SQL queries, foreign key referential integrity, and automated timestamps.

---

## 🛠️ Technology Stack

| Layer | Technologies |
|---|---|
| **Backend Framework** | Python 3.13, Flask 3.1.3 (Modular Blueprint Architecture) |
| **Database** | MySQL Server 8.0+, `mysql-connector-python` connection pool |
| **Frontend UI/UX** | HTML5, CSS3, JavaScript (ES6+), Bootstrap 5.3, Bootstrap Icons, Inter Typography |
| **AI / Computer Vision** | ONNX Runtime 1.31+, MobileNetV2 Deep Neural Network, NumPy 2.5+, Pillow (PIL) |
| **Security & Auth** | Werkzeug PBKDF2:SHA256 password hashing, server-side session cookies, role decorators |

---

## 🏗️ Project Architecture

```
E_WASTE_MANAGMENT/
├── app.py                     # Flask application factory & blueprint registry
├── config.py                  # Environment-driven app & database configuration
├── db.py                      # MySQL connection pool & parameterized query runner
├── create_admin.py            # CLI script to securely create admin accounts
├── train_model.py             # Transfer learning training pipeline with ONNX export
├── requirements.txt           # Python dependency manifest
├── .env                       # Environment variables (excluded from Git)
├── .gitignore                 # Git ignore rules
│
├── models/                    # AI Weights & Metadata
│   ├── mobilenetv2-7.onnx     # Deep Neural Network inference model (~14 MB)
│   └── synset.txt             # 1000-class ImageNet synset vocabulary
│
├── routes/                    # Modular Flask Blueprints
│   ├── auth.py                # Registration, login, session, and logout
│   ├── main.py                # Public landing page and about section
│   ├── seller.py              # Seller dashboard, listings, bids, and pickups
│   ├── buyer.py               # Buyer dashboard, marketplace, bidding, and orders
│   └── admin.py               # Admin dashboard, users, categories, rates, and logistics
│
├── templates/                 # Jinja2 HTML Templates
│   ├── base.html              # Public layout with navigation and footer
│   ├── dashboard_base.html    # SaaS dashboard layout with sidebar and topbar
│   ├── index.html             # High-converting landing page
│   ├── about.html             # Project mission, features, and tech stack
│   ├── auth/                  # Login & Register templates
│   ├── seller/                # Seller dashboard & new listing with AI Analysis
│   ├── buyer/                 # Buyer dashboard, marketplace & bidding templates
│   └── admin/                 # Admin control panel templates
│
├── static/                    # Static Assets
│   ├── css/
│   │   ├── style.css          # Public website styling
│   │   └── dashboard.css      # SaaS portal styles, status badges, data tables
│   └── uploads/               # Uploaded listing photographs
│
└── utils/                     # Helper Utilities
    ├── auth_helpers.py        # Password hashing & role-based route decorators
    ├── price_estimator.py     # Database rate lookup and fair scrap valuation
    ├── ai_engine.py           # Universal AI vision classifier & spatial scanner
    └── notifications.py       # Notification generation and retrieval helpers
```

---

## 🤖 Universal AI Classification Specifications

The AI engine identifies materials across **7 Core Categories**:

- **Category A: Electronic Waste:** Desktops, Laptops, Mobile Phones, Tablets, Monitors, TVs, Motherboards, RAM, CPUs, GPUs, HDDs, SSDs, Keyboards, Mice, Printers, Routers, Chargers, Cables, Batteries, Speakers, Appliances.
- **Category B: Metals and Scrap:** Copper, Aluminium, Iron, Steel, Brass, Bronze, Zinc, Lead, Stainless Steel, Wires, Pipes, Sheets, Containers.
- **Category C: Plastics:** PET (Bottles), HDPE/PP (Containers), LDPE (Packaging film), ABS (Casings), PVC (Conduits), Unidentified polymers.
- **Category D: Paper and Cardboard:** Corrugated cardboard boxes, Newsprint, Office paper, Books, Packaging.
- **Category E: Glass:** Beverage bottles, Jars, Flat window glass, Glass cullet.
- **Category F: Rubber, Textiles & Wood:** Vulcanized tyres, Rubber tubes, Textile waste, Wooden pallets.
- **Category G: Special Handling / Hazardous:** Swollen/damaged Li-ion batteries, Crushed electronics, Chemically contaminated scrap.

---

## 🚀 Running the Project Locally

### 1. Activate Virtual Environment
```powershell
cd D:\Project\E_WASTE_MANAGMENT
.\venv\Scripts\Activate.ps1
```

### 2. Verify Database Configuration
Ensure your `.env` contains the correct MySQL credentials:
```ini
DB_HOST=localhost
DB_PORT=3306
DB_USER=root
DB_PASSWORD=your_mysql_password
DB_NAME=e_waste_management
```

### 3. Start the Flask Server
```powershell
python app.py
```
Open your web browser and navigate to:
👉 **[http://127.0.0.1:5000/](http://127.0.0.1:5000/)**

---

## 🧪 Automated Test Suites

The project contains four automated test suites verifying all layers:

```powershell
# 1. Foundation & Database Connection Pool Test
python test_phase1.py

# 2. Authentication, Hashing & Session Test
python test_phase2.py

# 3. End-to-End Integration Test (Seller, Buyer, Bidding, Logistics, Admin)
python test_phase3_full.py

# 4. Universal AI Engine Test (Inference, Multi-Region Scanning, Hierarchy, REST API)
python test_ai_universal.py
```

---

## 👥 Creating Accounts for Demonstration

1. **Seller Account:** Navigate to `http://127.0.0.1:5000/auth/register` and select **"Sell Scrap"**.
2. **Buyer Account:** Navigate to `http://127.0.0.1:5000/auth/register` and select **"Buy Scrap"**.
3. **Administrator Account:** Execute the CLI utility:
   ```powershell
   python create_admin.py
   ```
   Follow the prompts to create an admin credential, then login via the standard login page.
