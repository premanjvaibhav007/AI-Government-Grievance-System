# Civic Complaint Priority Management System

An AI-powered civic complaint management system designed to help citizens report public issues and assist administrators in classifying, prioritizing, and managing complaints efficiently.

The system combines **AI-based complaint classification, priority prediction, location-based density analysis, geolocation, media attachments, and role-based dashboards** to streamline civic complaint management.

---

## 🚀 Features

### 👤 Citizen Features

* Citizen registration and login
* Submit civic complaints
* Add complaint title, description, and location
* Capture current location using browser geolocation
* Upload images with complaints
* Upload videos with complaints
* View submitted complaints
* Search and filter complaints
* Track complaint status
* Delete complaints

### 🛠️ Administrator Features

* Administrator login
* Superadmin and department-admin roles
* View registered complaints
* View complaint details
* Update complaint status
* Delete complaints
* Department-based complaint management
* Priority-based complaint handling

### 🤖 AI-Powered Classification

The system uses AI-based classification to determine:

* Complaint department
* Complaint priority

Priority levels:

| Priority | Description                                              |
| -------- | -------------------------------------------------------- |
| **P1**   | Critical / emergency issue requiring immediate attention |
| **P2**   | Significant issue requiring attention within days        |
| **P3**   | Minor or routine issue                                   |

### 📍 Location Intelligence

The system can capture a citizen's geographical coordinates through the browser's Geolocation API.

The backend uses the **Overpass API / OpenStreetMap data** to estimate nearby point-of-interest density.

Location density is classified as:

* **High**
* **Medium**
* **Low**

The final complaint priority combines complaint severity and location density.

Current weighting:

* Complaint severity: **70%**
* Location density: **30%**

### 📷 Media Attachments

Citizens can attach:

* Up to **5 images**
* Up to **3 videos**

Media data is processed by the application and associated with the complaint.

---

## 🏗️ System Architecture

```text
                    ┌──────────────────────┐
                    │      Citizen         │
                    │   Web Application    │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │    Flask REST API    │
                    │      server.py       │
                    └──────────┬───────────┘
                               │
             ┌─────────────────┼─────────────────┐
             │                 │                 │
             ▼                 ▼                 ▼
      ┌─────────────┐   ┌─────────────┐   ┌──────────────┐
      │ AI / Groq   │   │  Overpass   │   │  SQLAlchemy  │
      │ Classification│ │     API     │   │   Database   │
      │ + Priority  │   │   Density   │   │              │
      └─────────────┘   └─────────────┘   └──────────────┘
             │                 │                 │
             └─────────────────┼─────────────────┘
                               ▼
                    ┌──────────────────────┐
                    │ Final Complaint      │
                    │ Classification &     │
                    │ Priority             │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │   Admin Dashboard    │
                    │ Complaint Management │
                    └──────────────────────┘
```

---

## 📁 Project Structure

```text
civic-complaint-priority-management-system/
│
├── backend/
│   ├── server.py
│   ├── models.py
│   ├── database.py
│   ├── priority_classifier.py
│   ├── create_admins.py
│   ├── migrate_add_videos.py
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── run.sh
│   │
│   ├── complaint_agency_bert_classifier.joblib
│   ├── complaint_priority_model.joblib
│   └── label_encoder_bert.joblib
│
├── frontend/
│   ├── index.html
│   ├── about.html
│   ├── contact.html
│   ├── citizen-login.html
│   ├── citizen-signup.html
│   ├── citizen-dashboard.html
│   ├── admin-login.html
│   ├── admin-dashboard.html
│   ├── complaint-detail.html
│   ├── new-complaint.html
│   ├── app.js
│   ├── geo.js
│   ├── styles.css
│   │
│   └── assets/
│
└── README.md
```

---

## 🤖 ML Models

| Model | Purpose |
|-------|---------|
| BERT + SVM (`complaint_agency_bert_classifier.joblib`) | Classifies complaint text to one of 15 city departments |
| Logistic Regression (`complaint_priority_model.joblib`) | Assigns P1 / P2 / P3 priority from complaint description |
| Label Encoder (`label_encoder_bert.joblib`) | Decodes model output to department names |

Priority is further refined using real-time **Point of Interest (POI) density** from the Overpass API (OpenStreetMap), weighting complaints in high-density areas higher.

---

## 🏢 Supported Departments

- Department of Buildings
- Department of Consumer and Worker Protection
- Department of Education
- Department of Environmental Protection
- Department of Health and Mental Hygiene
- Department of Homeless Services
- Department of Housing Preservation and Development
- Department of Parks and Recreation
- Department of Sanitation
- Department of Transportation
- Economic Development Corporation
- New York City Police Department
- Office of Technology and Innovation
- Taxi and Limousine Commission

---

## ⚙️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python, Flask, Flask-CORS |
| Database | SQLite (dev) / PostgreSQL (production via Render) |
| ORM | SQLAlchemy |
| ML | scikit-learn, sentence-transformers (all-MiniLM-L6-v2) |
| NLP | BERT embeddings via HuggingFace |
| SMS OTP | Twilio |
| Geolocation | Browser Geolocation API + Overpass API |
| Frontend | Vanilla HTML, CSS, JavaScript |

---


# ⚙️ Installation and Setup

## 1. Clone the Repository

```bash
git clone https://github.com/sathvik011/civic-complaint-priority-management-system.git
```

Navigate into the project:

```bash
cd civic-complaint-priority-management-system
```

---

## 2. Create a Python Virtual Environment

### Windows

```powershell
python -m venv venv
```

Activate the virtual environment:

```powershell
venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3. Install Backend Dependencies

Navigate to the backend folder:

```bash
cd backend
```

Install the required Python packages:

```bash
python -m pip install -r requirements.txt
```

---

## 🔐 Environment Variables

The application requires environment variables for external services.

Create a `.env` file inside the `backend` directory if required by your configuration.

Example:

```env
GROQ_API_KEY=your_groq_api_key_here
```

**Never commit your actual API keys, passwords, or other secrets to GitHub.**

---

# ▶️ Running the Project

The application consists of:

* **Backend:** Flask REST API
* **Frontend:** HTML/CSS/JavaScript served using Python's built-in HTTP server

You need to run the backend and frontend in **two separate terminals**.

---

## 🐍 Backend

Open **Terminal 1**.

Navigate to the backend directory:

```bash
cd backend
```

Run the following commands **in this exact order**.

### Step 1 — Initialize the Database

```bash
python models.py
```

### Step 2 — Create Administrator Accounts

```bash
python create_admins.py
```

### Step 3 — Apply Video Database Migration

```bash
python migrate_add_videos.py
```

### Step 4 — Start the Flask Server

```bash
python server.py
```

The backend should now be available at:

```text
http://127.0.0.1:5000
```

**Keep Terminal 1 running.**

---

## 🌐 Frontend

Open **Terminal 2**.

Navigate to the frontend directory:

```bash
cd frontend
```

Start the frontend server:

```bash
python -m http.server 8080
```

The frontend should now be available at:

```text
http://localhost:8080
```

Open the following address in your browser:

**http://localhost:8080**

---

## 🔄 Complete Startup Sequence

### Terminal 1 — Backend

```bash
cd backend

python models.py
python create_admins.py
python migrate_add_videos.py
python server.py
```

Backend:

```text
http://127.0.0.1:5000
```

### Terminal 2 — Frontend

```bash
cd frontend

python -m http.server 8080
```

Frontend:

```text
http://localhost:8080
```

---

# 🔄 Complaint Processing Flow

```text
Citizen submits complaint
          │
          ▼
Title + Description + Location
          │
          ├──────────────────┐
          │                  │
          ▼                  ▼
    AI Classification    Geolocation
          │                  │
          ▼                  ▼
    Department +        Latitude /
      Priority           Longitude
                              │
                              ▼
                       Overpass API
                              │
                              ▼
                       Location Density
                              │
          ┌───────────────────┘
          ▼
   Final Priority Calculation
          │
          ▼
   Complaint Stored in Database
          │
          ▼
     Admin Dashboard
          │
          ▼
     Status Management
```

---

# 📊 Priority Calculation

The system classifies complaints into three priority levels:

```text
P1 → Critical
P2 → Moderate
P3 → Low
```

The priority system also considers location density.

Location density:

```text
High
Medium
Low
```

The final priority takes into account:

```text
Complaint Severity
        +
Location Density
```

with the current weighting:

```text
70% → Complaint Severity
30% → Location Density
```

This allows complaints in high-density or sensitive locations to receive additional consideration.

---

# 🏢 Department Classification

The AI classification system can route complaints to appropriate civic departments.

Departments supported by the application include categories such as:

* Municipal Corporation
* Police Department
* Fire Department
* Public Works Department
* Electricity
* Water Supply
* Health
* Traffic
* Housing
* Education
* Environment
* Parks and Gardens
* Consumer Protection
* Labor
* Social Welfare

---

# 👤 User Roles

## Citizen

Citizens can:

* Create an account
* Login
* Submit complaints
* Upload complaint media
* Provide location
* Track complaint status
* View their complaints
* Delete their complaints

## Department Administrator

Department administrators can:

* Login
* View complaints assigned to their department
* View complaint details
* Update complaint status
* Manage complaints

## Superadmin

The superadmin can:

* View complaints across departments
* Manage complaints
* Update complaint status
* Perform administrative operations

---

# 🗄️ Database

The application uses **SQLAlchemy** for database operations.

SQLite is used for local development.

The database contains information related to:

### Users

* User ID
* Name
* Email
* Password
* Role
* Department

### Complaints

* Complaint ID
* Title
* Description
* Location
* Department
* Priority
* Location density
* Status
* Registration timestamp
* Resolution timestamp
* Citizen ID
* Images
* Videos

---

## 🗄️ Database Schema

### Users
| Column | Type | Description |
|--------|------|-------------|
| id | Integer | Primary key |
| name | String | Full name |
| email | String | Unique email |
| password | String | Plain text (hash in production) |
| phone | String | Mobile number in E.164 format |
| role | String | `citizen`, `department_admin`, `superadmin` |
| department | String | Assigned department (admins only) |

### Complaints
| Column | Type | Description |
|--------|------|-------------|
| id | String (UUID) | Primary key |
| title | String | Short title |
| description | Text | Full complaint text |
| location | String | Location string or coordinates |
| department | String | ML-assigned department |
| status | String | Registered / In Progress / Resolved |
| priority | String | 1 (high) / 2 (medium) / 3 (low) |
| location_type | String | High / Medium / Low density |
| registered | DateTime | Submission timestamp |
| resolved | DateTime | Resolution timestamp |
| images | Text | JSON array of base64 image strings |
| videos | Text | JSON array of base64 video strings |
| citizen_id | Integer | Foreign key â†’ users.id |

---

# 🔌 API Endpoints

## Authentication

```text
POST /api/signup
POST /api/login
```

## Complaints

```text
POST   /api/complaints
GET    /api/complaints
GET    /api/complaints/user/<user_id>
PUT    /api/complaints/<complaint_id>
DELETE /api/complaints/<complaint_id>
```

---

# 📍 Geolocation

The frontend provides a location feature that allows citizens to use their current geographical position.

The browser's Geolocation API provides:

```text
Latitude
Longitude
```

These coordinates are sent to the backend along with the complaint.

The backend can then use the coordinates to query nearby locations through the **Overpass API** and determine the surrounding location density.

---

# 🖼️ Complaint Media

Citizens can attach media when submitting complaints.

Supported media includes:

* Images
* Videos

The application processes these attachments and associates them with the submitted complaint.

---

# 🚧 Current Limitations

* Local development uses SQLite.
* External AI services require appropriate API configuration.
* Geolocation requires browser permission.
* Location-density calculation depends on external Overpass API availability.
* Media storage requires additional consideration for production-scale applications.
* Additional security hardening is recommended before production deployment.

---

# 🔮 Future Enhancements

Possible future improvements include:

* JWT authentication
* Secure password hashing
* PostgreSQL integration
* Cloud media storage
* Email notifications
* SMS notifications
* Real-time complaint notifications
* SLA tracking
* Automatic escalation
* Complaint analytics dashboard
* Complaint heatmaps
* Complaint clustering
* Mobile application
* Improved AI model evaluation
* Production-ready Docker deployment
* Automated testing and CI/CD

---

# 🎯 Project Objective

The objective of the **Civic Complaint Priority Management System** is to provide an intelligent platform for managing civic complaints.

The system helps:

1. Citizens report public issues.
2. AI classify complaints.
3. Route complaints toward appropriate departments.
4. Determine complaint priority.
5. Consider geographical context.
6. Help administrators manage and resolve complaints efficiently.

By combining AI-based classification with location intelligence, the system aims to improve the efficiency and responsiveness of civic complaint management.

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

---

> Built as a civic technology project to demonstrate AI-assisted complaint routing for municipal governments.
