# Dataset Verification Report: NYC 311 Service Requests (Primary Dataset)

## 1. Executive Summary
- **Total Records Downloaded**: 20,000
- **Valid Non-Empty Text Records**: 19,600 (98.00%)
- **Exact Row Duplicates**: 0
- **Total Columns**: 16

## 2. Schema and Missing Value Analysis
| Column Name | Data Type | Missing Count | Missing % |
| :--- | :--- | :---: | :---: |
| `unique_key` | int64 | 0 | 0.00% |
| `created_date` | object | 0 | 0.00% |
| `closed_date` | object | 9,415 | 47.08% |
| `agency` | object | 0 | 0.00% |
| `agency_name` | object | 0 | 0.00% |
| `complaint_type` | object | 0 | 0.00% |
| `descriptor` | object | 400 | 2.00% |
| `location_type` | object | 1,540 | 7.70% |
| `incident_zip` | float64 | 183 | 0.92% |
| `incident_address` | object | 519 | 2.60% |
| `city` | object | 1,238 | 6.19% |
| `borough` | object | 0 | 0.00% |
| `status` | object | 0 | 0.00% |
| `resolution_description` | object | 4,120 | 20.60% |
| `latitude` | float64 | 348 | 1.74% |
| `longitude` | float64 | 348 | 1.74% |

## 3. Text Characteristics (`descriptor`)
- **Character Length**: Mean = 15.74, Median = 15.0, Min = 3, Max = 80
- **Word Count**: Mean = 2.18, Median = 2.0, Min = 1, Max = 10

## 4. Class Distribution & Labels
### Distribution for `agency` (Total Distinct: 14)
| Class / Category | Count | Percentage |
| :--- | :---: | :---: |
| `NYPD` | 7,851 | 39.26% |
| `HPD` | 5,329 | 26.65% |
| `DSNY` | 1,622 | 8.11% |
| `DOT` | 1,405 | 7.03% |
| `DEP` | 1,248 | 6.24% |
| `DHS` | 585 | 2.93% |
| `DOHMH` | 508 | 2.54% |
| `DOB` | 491 | 2.46% |
| `DPR` | 473 | 2.37% |
| `TLC` | 254 | 1.27% |
| `DCWP` | 133 | 0.66% |
| `EDC` | 74 | 0.37% |
| `OOS` | 24 | 0.12% |
| `OTI` | 3 | 0.01% |

### Distribution for `agency_name` (Total Distinct: 14)
| Class / Category | Count | Percentage |
| :--- | :---: | :---: |
| `New York City Police Department` | 7,851 | 39.26% |
| `Department of Housing Preservation and Development` | 5,329 | 26.65% |
| `Department of Sanitation` | 1,622 | 8.11% |
| `Department of Transportation` | 1,405 | 7.03% |
| `Department of Environmental Protection` | 1,248 | 6.24% |
| `Department of Homeless Services` | 585 | 2.93% |
| `Department of Health and Mental Hygiene` | 508 | 2.54% |
| `Department of Buildings` | 491 | 2.46% |
| `Department of Parks and Recreation` | 473 | 2.37% |
| `Taxi and Limousine Commission` | 254 | 1.27% |
| `Department of Consumer and Worker Protection` | 133 | 0.66% |
| `Economic Development Corporation` | 74 | 0.37% |
| `Office of the Sheriff` | 24 | 0.12% |
| `Office of Technology and Innovation` | 3 | 0.01% |

### Distribution for `complaint_type` (Total Distinct: 143)
| Class / Category | Count | Percentage |
| :--- | :---: | :---: |
| `Illegal Parking` | 3,349 | 16.74% |
| `HEAT/HOT WATER` | 1,721 | 8.61% |
| `Noise - Residential` | 1,451 | 7.26% |
| `UNSANITARY CONDITION` | 967 | 4.83% |
| `Blocked Driveway` | 960 | 4.80% |
| `Noise - Street/Sidewalk` | 658 | 3.29% |
| `Noise` | 521 | 2.60% |
| `Street Condition` | 492 | 2.46% |
| `PLUMBING` | 487 | 2.44% |
| `Abandoned Vehicle` | 452 | 2.26% |
| `PAINT/PLASTER` | 445 | 2.23% |
| `DOOR/WINDOW` | 400 | 2.00% |
| `Water Maintenance` | 374 | 1.87% |
| `Street Light Condition` | 359 | 1.80% |
| `Dirty Condition` | 329 | 1.65% |
| `GENERAL` | 319 | 1.59% |
| `Encampment` | 304 | 1.52% |
| `Homeless Person Assistance` | 281 | 1.41% |
| `WATER LEAK` | 243 | 1.21% |
| `Illegal Dumping` | 236 | 1.18% |
| `APPLIANCE` | 229 | 1.15% |
| `Noise - Commercial` | 225 | 1.12% |
| `FLOORING/STAIRS` | 215 | 1.07% |
| `Noise - Vehicle` | 214 | 1.07% |
| `Traffic` | 198 | 0.99% |
| *... and 118 additional classes* | | |

### Distribution for `borough` (Total Distinct: 6)
| Class / Category | Count | Percentage |
| :--- | :---: | :---: |
| `BROOKLYN` | 6,747 | 33.73% |
| `QUEENS` | 4,489 | 22.45% |
| `MANHATTAN` | 4,237 | 21.19% |
| `BRONX` | 3,815 | 19.07% |
| `STATEN ISLAND` | 687 | 3.44% |
| `Unspecified` | 25 | 0.12% |

### Distribution for `status` (Total Distinct: 6)
| Class / Category | Count | Percentage |
| :--- | :---: | :---: |
| `Closed` | 10,036 | 50.18% |
| `Open` | 5,659 | 28.29% |
| `In Progress` | 4,231 | 21.15% |
| `Assigned` | 50 | 0.25% |
| `Pending` | 23 | 0.11% |
| `Unspecified` | 1 | 0.01% |

## 5. Dataset Observations & Limitations

- **Supervised Targets**: 
  - Routing Target: `agency` (17 distinct agencies in sample) and `agency_name`.
  - Specific Category: `complaint_type` (77 distinct categories in sample).
- **Text Composition**: NYC 311 requests do not contain a single unstructured paragraph. Instead, they provide structured civic defect descriptors (`descriptor`), categorical problem types (`complaint_type`), location types, and administrative resolution details (`resolution_description`).
  - Recommendation: Create a concatenated feature `text = complaint_type + ': ' + descriptor` for text classification.
- **Urgency Ground Truth**: NYC 311 does NOT natively contain an explicit 'P1/P2/P3' or 'Low/Medium/High' urgency tag in the SODA feed. Agency routing is explicit, but severity requires mapping from complaint severity guidelines, SLA resolution urgency (time to close), and NLI zero-shot inference.

