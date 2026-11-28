-- =====================================================================
-- AI-Based Government Grievance Classification & Priority Management
-- Relational Database Schema (MySQL 8.0+)
-- =====================================================================

CREATE DATABASE IF NOT EXISTS `grievance_system` 
DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;

USE `grievance_system`;

-- 1. Users Table
CREATE TABLE IF NOT EXISTS `users` (
    `id` BIGINT AUTO_INCREMENT PRIMARY KEY,
    `name` VARCHAR(100) NOT NULL,
    `email` VARCHAR(150) NOT NULL UNIQUE,
    `password_hash` VARCHAR(255) NOT NULL,
    `role` ENUM('ROLE_CITIZEN', 'ROLE_ADMIN', 'ROLE_OFFICER') NOT NULL DEFAULT 'ROLE_CITIZEN',
    `created_at` DATETIME DEFAULT CURRENT_TIMESTAMP,
    INDEX `idx_users_email` (`email`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 2. Departments Table
CREATE TABLE IF NOT EXISTS `departments` (
    `id` BIGINT AUTO_INCREMENT PRIMARY KEY,
    `department_name` VARCHAR(120) NOT NULL UNIQUE,
    `description` TEXT,
    `contact_email` VARCHAR(150),
    `created_at` DATETIME DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 3. Complaints Table
CREATE TABLE IF NOT EXISTS `complaints` (
    `id` BIGINT AUTO_INCREMENT PRIMARY KEY,
    `user_id` BIGINT NOT NULL,
    `department_id` BIGINT NULL,
    `complaint_text` TEXT NOT NULL,
    `location` VARCHAR(150) DEFAULT 'Unspecified',
    `complaint_category` VARCHAR(100) NOT NULL,
    `urgency_level` ENUM('Low', 'Medium', 'High') NOT NULL,
    `priority_level` ENUM('P1', 'P2', 'P3') NOT NULL,
    `category_confidence` DECIMAL(5, 4) NOT NULL,
    `status` ENUM('SUBMITTED', 'UNDER_REVIEW', 'ASSIGNED', 'IN_PROGRESS', 'RESOLVED', 'REJECTED') NOT NULL DEFAULT 'SUBMITTED',
    `created_at` DATETIME DEFAULT CURRENT_TIMESTAMP,
    `updated_at` DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    CONSTRAINT `fk_complaints_user` FOREIGN KEY (`user_id`) REFERENCES `users` (`id`) ON DELETE CASCADE,
    CONSTRAINT `fk_complaints_dept` FOREIGN KEY (`department_id`) REFERENCES `departments` (`id`) ON DELETE SET NULL,
    INDEX `idx_complaints_status` (`status`),
    INDEX `idx_complaints_priority` (`priority_level`),
    INDEX `idx_complaints_urgency` (`urgency_level`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 4. AI Complaint Predictions Audit Table
CREATE TABLE IF NOT EXISTS `complaint_predictions` (
    `id` BIGINT AUTO_INCREMENT PRIMARY KEY,
    `complaint_id` BIGINT NOT NULL,
    `predicted_category` VARCHAR(100) NOT NULL,
    `category_confidence` DECIMAL(5, 4) NOT NULL,
    `predicted_urgency` VARCHAR(50) NOT NULL,
    `nli_scores` JSON NOT NULL,
    `priority_score` DECIMAL(4, 3) NOT NULL,
    `model_version` VARCHAR(50) NOT NULL,
    `created_at` DATETIME DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT `fk_pred_complaint` FOREIGN KEY (`complaint_id`) REFERENCES `complaints` (`id`) ON DELETE CASCADE,
    INDEX `idx_pred_complaint` (`complaint_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 5. Complaint Status & Override History
CREATE TABLE IF NOT EXISTS `complaint_status_history` (
    `id` BIGINT AUTO_INCREMENT PRIMARY KEY,
    `complaint_id` BIGINT NOT NULL,
    `previous_status` VARCHAR(50),
    `new_status` VARCHAR(50) NOT NULL,
    `changed_by` VARCHAR(100) NOT NULL,
    `remarks` TEXT,
    `is_override` BOOLEAN DEFAULT FALSE,
    `created_at` DATETIME DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT `fk_history_complaint` FOREIGN KEY (`complaint_id`) REFERENCES `complaints` (`id`) ON DELETE CASCADE,
    INDEX `idx_history_complaint` (`complaint_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Initial Seed Data: Default Departments
INSERT INTO `departments` (`department_name`, `description`, `contact_email`) VALUES
('Department of Transportation', 'Streets, traffic signals, potholes, highway maintenance', 'dot@city.gov'),
('Department of Environmental Protection', 'Water supply, sewage, stormwater, water leaks', 'dep@city.gov'),
('Department of Housing Preservation', 'Heating, hot water, building maintenance, paint/plaster', 'hpd@city.gov'),
('Police Department', 'Noise violations, illegal parking, public disturbance', 'nypd@city.gov'),
('Department of Sanitation', 'Illegal dumping, dirty sidewalks, missed trash collection', 'dsny@city.gov'),
('Power & Electricity Authority', 'Power outages, electrical hazard, streetlight faults', 'power@city.gov')
ON DUPLICATE KEY UPDATE `description` = VALUES(`description`);

-- Initial Seed Data: Default Admin & Citizen User
-- Passwords hashed via BCrypt for 'admin123' and 'citizen123'
INSERT INTO `users` (`name`, `email`, `password_hash`, `role`) VALUES
('System Administrator', 'admin@city.gov', '$2a$10$wT0XUv3sI33fQeK/fXh1jO5N/fVdY/y7G4YxGjB3z7n7Cg1yqgZeq', 'ROLE_ADMIN'),
('Citizen Demo', 'citizen@demo.org', '$2a$10$wT0XUv3sI33fQeK/fXh1jO5N/fVdY/y7G4YxGjB3z7n7Cg1yqgZeq', 'ROLE_CITIZEN')
ON DUPLICATE KEY UPDATE `name` = VALUES(`name`);

