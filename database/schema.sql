-- MySQL 8.0 Schema for AI-Enhanced Photo-Based Travel Recommendation System
-- Compatible with PRD v1.0 (India Top 500 Hubs, Sub-Place Clusters, Social Graph, Stays, Food & Transit)

CREATE DATABASE IF NOT EXISTS travel_recommendation_db
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE travel_recommendation_db;

CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(64) NOT NULL UNIQUE,
    email VARCHAR(160) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    role VARCHAR(32) NOT NULL DEFAULT 'user',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS user_profiles (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL UNIQUE,
    full_name VARCHAR(120) NOT NULL DEFAULT '',
    preferred_categories VARCHAR(500) NOT NULL DEFAULT 'temple,nature,heritage',
    home_city VARCHAR(120) NOT NULL DEFAULT '',
    privacy_level VARCHAR(32) NOT NULL DEFAULT 'friends',
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    CONSTRAINT fk_profile_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS destinations (
    id INT AUTO_INCREMENT PRIMARY KEY,
    parent_hub_id INT NULL,
    name VARCHAR(160) NOT NULL,
    state VARCHAR(100) NOT NULL,
    region VARCHAR(40) NOT NULL DEFAULT 'South',
    country VARCHAR(80) NOT NULL DEFAULT 'India',
    category VARCHAR(80) NOT NULL,
    description TEXT NOT NULL,
    latitude DOUBLE NOT NULL,
    longitude DOUBLE NOT NULL,
    is_top_500 BOOLEAN NOT NULL DEFAULT TRUE,
    best_season VARCHAR(120) NOT NULL DEFAULT 'October to March',
    image_url VARCHAR(500) NOT NULL DEFAULT '',
    avg_rating DOUBLE NOT NULL DEFAULT 4.5,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_dest_hub (parent_hub_id),
    INDEX idx_dest_geo (latitude, longitude),
    INDEX idx_dest_category (category),
    CONSTRAINT fk_dest_parent_hub FOREIGN KEY (parent_hub_id) REFERENCES destinations(id) ON DELETE SET NULL
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS destination_images (
    id INT AUTO_INCREMENT PRIMARY KEY,
    destination_id INT NOT NULL,
    image_path VARCHAR(500) NOT NULL,
    embedding_index_id INT NULL,
    caption VARCHAR(255) NOT NULL DEFAULT '',
    is_primary BOOLEAN NOT NULL DEFAULT FALSE,
    CONSTRAINT fk_dest_img_dest FOREIGN KEY (destination_id) REFERENCES destinations(id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS uploaded_images (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    file_path VARCHAR(500) NOT NULL,
    source_url VARCHAR(600) NULL,
    exif_lat DOUBLE NULL,
    exif_lon DOUBLE NULL,
    width INT NULL,
    height INT NULL,
    uploaded_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_upload_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS image_analysis (
    id INT AUTO_INCREMENT PRIMARY KEY,
    uploaded_image_id INT NOT NULL,
    predicted_destination_id INT NULL,
    confidence_score DOUBLE NOT NULL DEFAULT 0.0,
    model_used VARCHAR(80) NOT NULL DEFAULT 'hybrid-opencv',
    needs_clarification BOOLEAN NOT NULL DEFAULT FALSE,
    confirmed_destination_id INT NULL,
    analysis_notes TEXT NOT NULL,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_analysis_upload FOREIGN KEY (uploaded_image_id) REFERENCES uploaded_images(id) ON DELETE CASCADE,
    CONSTRAINT fk_analysis_pred FOREIGN KEY (predicted_destination_id) REFERENCES destinations(id) ON DELETE SET NULL,
    CONSTRAINT fk_analysis_conf FOREIGN KEY (confirmed_destination_id) REFERENCES destinations(id) ON DELETE SET NULL
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS user_connections (
    id INT AUTO_INCREMENT PRIMARY KEY,
    requester_id INT NOT NULL,
    addressee_id INT NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'pending',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY uq_connection_pair (requester_id, addressee_id),
    CONSTRAINT fk_conn_req FOREIGN KEY (requester_id) REFERENCES users(id) ON DELETE CASCADE,
    CONSTRAINT fk_conn_addr FOREIGN KEY (addressee_id) REFERENCES users(id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS user_activities (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    activity_type VARCHAR(64) NOT NULL,
    destination_id INT NULL,
    details VARCHAR(500) NOT NULL DEFAULT '',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_act_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    CONSTRAINT fk_act_dest FOREIGN KEY (destination_id) REFERENCES destinations(id) ON DELETE SET NULL
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS ratings (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    destination_id INT NOT NULL,
    score INT NOT NULL,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_user_dest_rating (user_id, destination_id),
    CONSTRAINT fk_rating_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    CONSTRAINT fk_rating_dest FOREIGN KEY (destination_id) REFERENCES destinations(id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS reviews (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    destination_id INT NOT NULL,
    rating_value INT NOT NULL,
    title VARCHAR(160) NOT NULL DEFAULT '',
    comment TEXT NOT NULL,
    visit_date VARCHAR(40) NOT NULL DEFAULT '',
    sentiment_label VARCHAR(32) NOT NULL DEFAULT 'positive',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_review_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    CONSTRAINT fk_review_dest FOREIGN KEY (destination_id) REFERENCES destinations(id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS recommendations (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    uploaded_image_id INT NULL,
    destination_id INT NOT NULL,
    score_image DOUBLE NOT NULL DEFAULT 0.0,
    score_geo DOUBLE NOT NULL DEFAULT 0.0,
    score_pref DOUBLE NOT NULL DEFAULT 0.0,
    score_social DOUBLE NOT NULL DEFAULT 0.0,
    final_score DOUBLE NOT NULL DEFAULT 0.0,
    distance_km DOUBLE NULL,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_rec_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    CONSTRAINT fk_rec_upload FOREIGN KEY (uploaded_image_id) REFERENCES uploaded_images(id) ON DELETE SET NULL,
    CONSTRAINT fk_rec_dest FOREIGN KEY (destination_id) REFERENCES destinations(id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS local_amenities (
    id INT AUTO_INCREMENT PRIMARY KEY,
    destination_id INT NOT NULL,
    amenity_type VARCHAR(40) NOT NULL,
    diet_type VARCHAR(32) NOT NULL DEFAULT 'Stay',
    name VARCHAR(160) NOT NULL,
    specialty VARCHAR(255) NOT NULL DEFAULT '',
    price_tier VARCHAR(40) NOT NULL DEFAULT 'Moderate',
    latitude DOUBLE NOT NULL,
    longitude DOUBLE NOT NULL,
    rating DOUBLE NOT NULL DEFAULT 4.2,
    address VARCHAR(255) NOT NULL DEFAULT '',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_amenity_dest FOREIGN KEY (destination_id) REFERENCES destinations(id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS nearby_spots (
    id INT AUTO_INCREMENT PRIMARY KEY,
    destination_id INT NOT NULL,
    name VARCHAR(160) NOT NULL,
    category VARCHAR(80) NOT NULL,
    description VARCHAR(500) NOT NULL,
    distance_km DOUBLE NOT NULL,
    travel_time VARCHAR(64) NOT NULL DEFAULT '',
    image_url VARCHAR(500) NOT NULL DEFAULT '',
    latitude DOUBLE NOT NULL,
    longitude DOUBLE NOT NULL,
    CONSTRAINT fk_nearby_dest FOREIGN KEY (destination_id) REFERENCES destinations(id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS transit_routes (
    id INT AUTO_INCREMENT PRIMARY KEY,
    origin_destination_id INT NOT NULL,
    boarding_point VARCHAR(160) NOT NULL,
    target_town VARCHAR(160) NOT NULL,
    transport_mode VARCHAR(40) NOT NULL DEFAULT 'bus',
    operator_name VARCHAR(120) NOT NULL DEFAULT '',
    frequency_notes VARCHAR(255) NOT NULL DEFAULT '',
    estimated_fare VARCHAR(80) NOT NULL DEFAULT '',
    booking_url VARCHAR(500) NOT NULL DEFAULT '',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_transit_origin FOREIGN KEY (origin_destination_id) REFERENCES destinations(id) ON DELETE CASCADE
) ENGINE=InnoDB;