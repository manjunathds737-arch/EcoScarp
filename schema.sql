-- EcoScrap Database Schema Dump
-- Safe idempotent initialization

-- Table structure for `bids`
CREATE TABLE IF NOT EXISTS `bids` (
  `bid_id` int NOT NULL AUTO_INCREMENT,
  `listing_id` int NOT NULL,
  `buyer_id` int NOT NULL,
  `bid_amount` decimal(12,2) NOT NULL,
  `message` text COLLATE utf8mb4_unicode_ci,
  `bid_status` enum('pending','accepted','rejected','withdrawn') COLLATE utf8mb4_unicode_ci DEFAULT 'pending',
  `created_at` timestamp NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` timestamp NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`bid_id`),
  UNIQUE KEY `uq_listing_buyer` (`listing_id`,`buyer_id`),
  KEY `idx_bids_listing` (`listing_id`),
  KEY `idx_bids_buyer` (`buyer_id`),
  KEY `idx_bids_status` (`bid_status`),
  CONSTRAINT `fk_bid_buyer` FOREIGN KEY (`buyer_id`) REFERENCES `users` (`user_id`) ON DELETE RESTRICT,
  CONSTRAINT `fk_bid_listing` FOREIGN KEY (`listing_id`) REFERENCES `listings` (`listing_id`) ON DELETE RESTRICT,
  CONSTRAINT `chk_bid_amount` CHECK ((`bid_amount` > 0))
) ENGINE=InnoDB AUTO_INCREMENT=11 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Table structure for `categories`
CREATE TABLE IF NOT EXISTS `categories` (
  `category_id` int NOT NULL AUTO_INCREMENT,
  `category_name` varchar(100) COLLATE utf8mb4_unicode_ci NOT NULL,
  `description` text COLLATE utf8mb4_unicode_ci,
  `created_at` timestamp NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`category_id`),
  UNIQUE KEY `category_name` (`category_name`)
) ENGINE=InnoDB AUTO_INCREMENT=3 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Table structure for `item_types`
CREATE TABLE IF NOT EXISTS `item_types` (
  `item_type_id` int NOT NULL AUTO_INCREMENT,
  `category_id` int NOT NULL,
  `item_name` varchar(100) COLLATE utf8mb4_unicode_ci NOT NULL,
  `description` text COLLATE utf8mb4_unicode_ci,
  `created_at` timestamp NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`item_type_id`),
  UNIQUE KEY `item_name` (`item_name`),
  KEY `fk_item_category` (`category_id`),
  CONSTRAINT `fk_item_category` FOREIGN KEY (`category_id`) REFERENCES `categories` (`category_id`) ON DELETE RESTRICT ON UPDATE CASCADE
) ENGINE=InnoDB AUTO_INCREMENT=12 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Table structure for `listings`
CREATE TABLE IF NOT EXISTS `listings` (
  `listing_id` int NOT NULL AUTO_INCREMENT,
  `seller_id` int NOT NULL,
  `item_type_id` int NOT NULL,
  `image_path` varchar(255) COLLATE utf8mb4_unicode_ci NOT NULL,
  `predicted_item_name` varchar(100) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `ai_confidence` decimal(5,2) DEFAULT NULL,
  `identification_method` enum('ai','manual') COLLATE utf8mb4_unicode_ci DEFAULT 'ai',
  `weight_kg` decimal(10,2) NOT NULL,
  `condition_grade` enum('good','fair','poor') COLLATE utf8mb4_unicode_ci NOT NULL,
  `estimated_rate_per_kg` decimal(10,2) DEFAULT NULL,
  `estimated_price` decimal(12,2) DEFAULT NULL,
  `pickup_address` text COLLATE utf8mb4_unicode_ci NOT NULL,
  `city` varchar(100) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `state` varchar(100) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `pincode` varchar(10) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `latitude` decimal(10,7) DEFAULT NULL,
  `longitude` decimal(10,7) DEFAULT NULL,
  `listing_status` enum('pending','available','bid_selected','pickup_scheduled','completed','cancelled') COLLATE utf8mb4_unicode_ci DEFAULT 'pending',
  `description` text COLLATE utf8mb4_unicode_ci,
  `created_at` timestamp NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` timestamp NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`listing_id`),
  KEY `idx_listing_seller` (`seller_id`),
  KEY `idx_listing_status` (`listing_status`),
  KEY `idx_listing_item` (`item_type_id`),
  KEY `idx_listing_city` (`city`),
  CONSTRAINT `fk_listing_item` FOREIGN KEY (`item_type_id`) REFERENCES `item_types` (`item_type_id`) ON DELETE RESTRICT,
  CONSTRAINT `fk_listing_seller` FOREIGN KEY (`seller_id`) REFERENCES `users` (`user_id`) ON DELETE RESTRICT,
  CONSTRAINT `chk_ai_confidence` CHECK (((`ai_confidence` is null) or (`ai_confidence` between 0 and 100))),
  CONSTRAINT `chk_listing_price` CHECK ((((`estimated_rate_per_kg` is null) or (`estimated_rate_per_kg` >= 0)) and ((`estimated_price` is null) or (`estimated_price` >= 0)))),
  CONSTRAINT `chk_listing_weight` CHECK ((`weight_kg` > 0))
) ENGINE=InnoDB AUTO_INCREMENT=22 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Table structure for `notifications`
CREATE TABLE IF NOT EXISTS `notifications` (
  `notification_id` int NOT NULL AUTO_INCREMENT,
  `user_id` int NOT NULL,
  `title` varchar(150) COLLATE utf8mb4_unicode_ci NOT NULL,
  `message` text COLLATE utf8mb4_unicode_ci NOT NULL,
  `notification_type` enum('new_bid','bid_accepted','bid_rejected','pickup_update','transaction_update','general') COLLATE utf8mb4_unicode_ci DEFAULT 'general',
  `is_read` tinyint(1) DEFAULT '0',
  `created_at` timestamp NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`notification_id`),
  KEY `idx_notifications_user` (`user_id`),
  KEY `idx_notifications_read` (`is_read`),
  CONSTRAINT `fk_notification_user` FOREIGN KEY (`user_id`) REFERENCES `users` (`user_id`) ON DELETE CASCADE
) ENGINE=InnoDB AUTO_INCREMENT=49 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Table structure for `password_reset_otps`
CREATE TABLE IF NOT EXISTS `password_reset_otps` (
  `id` int NOT NULL AUTO_INCREMENT,
  `user_id` int NOT NULL,
  `otp_hash` varchar(255) COLLATE utf8mb4_unicode_ci NOT NULL,
  `recovery_method` enum('email','phone') COLLATE utf8mb4_unicode_ci NOT NULL,
  `target_destination` varchar(150) COLLATE utf8mb4_unicode_ci NOT NULL,
  `expires_at` datetime NOT NULL,
  `attempts` int DEFAULT '0',
  `is_used` tinyint(1) DEFAULT '0',
  `reset_token` varchar(255) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `reset_token_expires_at` datetime DEFAULT NULL,
  `created_at` timestamp NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  KEY `idx_user_id` (`user_id`),
  KEY `idx_reset_token` (`reset_token`),
  CONSTRAINT `password_reset_otps_ibfk_1` FOREIGN KEY (`user_id`) REFERENCES `users` (`user_id`) ON DELETE CASCADE
) ENGINE=InnoDB AUTO_INCREMENT=23 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Table structure for `pickup_details`
CREATE TABLE IF NOT EXISTS `pickup_details` (
  `pickup_id` int NOT NULL AUTO_INCREMENT,
  `transaction_id` int NOT NULL,
  `pickup_address` text COLLATE utf8mb4_unicode_ci NOT NULL,
  `city` varchar(100) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `pincode` varchar(10) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `latitude` decimal(10,7) DEFAULT NULL,
  `longitude` decimal(10,7) DEFAULT NULL,
  `scheduled_date` datetime DEFAULT NULL,
  `pickup_status` enum('not_scheduled','scheduled','collected','delivered','cancelled') COLLATE utf8mb4_unicode_ci DEFAULT 'not_scheduled',
  `pickup_notes` text COLLATE utf8mb4_unicode_ci,
  `created_at` timestamp NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` timestamp NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`pickup_id`),
  UNIQUE KEY `transaction_id` (`transaction_id`),
  CONSTRAINT `fk_pickup_transaction` FOREIGN KEY (`transaction_id`) REFERENCES `transactions` (`transaction_id`) ON DELETE RESTRICT
) ENGINE=InnoDB AUTO_INCREMENT=11 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Table structure for `price_rates`
CREATE TABLE IF NOT EXISTS `price_rates` (
  `rate_id` int NOT NULL AUTO_INCREMENT,
  `item_type_id` int NOT NULL,
  `condition_grade` enum('good','fair','poor') COLLATE utf8mb4_unicode_ci NOT NULL,
  `rate_per_kg` decimal(10,2) NOT NULL,
  `valid_from` date NOT NULL,
  `valid_until` date DEFAULT NULL,
  `is_active` tinyint(1) DEFAULT '1',
  `created_at` timestamp NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` timestamp NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`rate_id`),
  UNIQUE KEY `uq_item_condition_date` (`item_type_id`,`condition_grade`,`valid_from`),
  CONSTRAINT `fk_rate_item` FOREIGN KEY (`item_type_id`) REFERENCES `item_types` (`item_type_id`) ON DELETE RESTRICT ON UPDATE CASCADE,
  CONSTRAINT `chk_rate_positive` CHECK ((`rate_per_kg` >= 0))
) ENGINE=InnoDB AUTO_INCREMENT=34 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Table structure for `transactions`
CREATE TABLE IF NOT EXISTS `transactions` (
  `transaction_id` int NOT NULL AUTO_INCREMENT,
  `listing_id` int NOT NULL,
  `accepted_bid_id` int NOT NULL,
  `seller_id` int NOT NULL,
  `buyer_id` int NOT NULL,
  `final_amount` decimal(12,2) NOT NULL,
  `transaction_status` enum('confirmed','pickup_pending','in_progress','completed','cancelled') COLLATE utf8mb4_unicode_ci DEFAULT 'confirmed',
  `payment_status` enum('pending','paid','failed') COLLATE utf8mb4_unicode_ci DEFAULT 'pending',
  `transaction_date` timestamp NULL DEFAULT CURRENT_TIMESTAMP,
  `completed_at` datetime DEFAULT NULL,
  PRIMARY KEY (`transaction_id`),
  UNIQUE KEY `listing_id` (`listing_id`),
  UNIQUE KEY `accepted_bid_id` (`accepted_bid_id`),
  KEY `idx_transactions_seller` (`seller_id`),
  KEY `idx_transactions_buyer` (`buyer_id`),
  KEY `idx_transactions_status` (`transaction_status`),
  CONSTRAINT `fk_transaction_bid` FOREIGN KEY (`accepted_bid_id`) REFERENCES `bids` (`bid_id`),
  CONSTRAINT `fk_transaction_buyer` FOREIGN KEY (`buyer_id`) REFERENCES `users` (`user_id`),
  CONSTRAINT `fk_transaction_listing` FOREIGN KEY (`listing_id`) REFERENCES `listings` (`listing_id`),
  CONSTRAINT `fk_transaction_seller` FOREIGN KEY (`seller_id`) REFERENCES `users` (`user_id`),
  CONSTRAINT `chk_transaction_amount` CHECK ((`final_amount` > 0))
) ENGINE=InnoDB AUTO_INCREMENT=11 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Table structure for `users`
CREATE TABLE IF NOT EXISTS `users` (
  `user_id` int NOT NULL AUTO_INCREMENT,
  `full_name` varchar(100) COLLATE utf8mb4_unicode_ci NOT NULL,
  `email` varchar(150) COLLATE utf8mb4_unicode_ci NOT NULL,
  `password_hash` varchar(255) COLLATE utf8mb4_unicode_ci NOT NULL,
  `phone` varchar(15) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `role` enum('seller','buyer','admin') COLLATE utf8mb4_unicode_ci NOT NULL,
  `account_status` enum('active','inactive','blocked') COLLATE utf8mb4_unicode_ci DEFAULT 'active',
  `created_at` timestamp NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` timestamp NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`user_id`),
  UNIQUE KEY `email` (`email`),
  UNIQUE KEY `phone` (`phone`),
  KEY `idx_users_role` (`role`),
  KEY `idx_users_status` (`account_status`)
) ENGINE=InnoDB AUTO_INCREMENT=63 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Table structure for `ai_feedback` (human-in-the-loop review queue, never auto-treated as ground truth)
CREATE TABLE IF NOT EXISTS `ai_feedback` (
  `feedback_id` int NOT NULL AUTO_INCREMENT,
  `listing_id` int DEFAULT NULL,
  `seller_id` int NOT NULL,
  `image_path` varchar(255) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `model_version` varchar(80) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `predicted_class` varchar(100) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `predicted_category` varchar(100) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `prediction_confidence` decimal(5,2) DEFAULT NULL,
  `seller_confirmed_class` varchar(100) COLLATE utf8mb4_unicode_ci NOT NULL,
  `seller_item_type_id` int DEFAULT NULL,
  `user_action` enum('confirmed','corrected','manual_fallback') COLLATE utf8mb4_unicode_ci NOT NULL DEFAULT 'corrected',
  `review_status` enum('pending_review','approved','rejected') COLLATE utf8mb4_unicode_ci NOT NULL DEFAULT 'pending_review',
  `reviewed_by` int DEFAULT NULL,
  `reviewed_at` datetime DEFAULT NULL,
  `review_notes` text COLLATE utf8mb4_unicode_ci,
  `created_at` timestamp NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`feedback_id`),
  KEY `idx_ai_fb_status` (`review_status`),
  KEY `idx_ai_fb_seller` (`seller_id`),
  KEY `idx_ai_fb_listing` (`listing_id`),
  KEY `idx_ai_fb_created` (`created_at`),
  CONSTRAINT `fk_ai_fb_listing` FOREIGN KEY (`listing_id`) REFERENCES `listings` (`listing_id`) ON DELETE SET NULL,
  CONSTRAINT `fk_ai_fb_seller` FOREIGN KEY (`seller_id`) REFERENCES `users` (`user_id`) ON DELETE CASCADE,
  CONSTRAINT `fk_ai_fb_item` FOREIGN KEY (`seller_item_type_id`) REFERENCES `item_types` (`item_type_id`) ON DELETE SET NULL,
  CONSTRAINT `fk_ai_fb_reviewer` FOREIGN KEY (`reviewed_by`) REFERENCES `users` (`user_id`) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- View structure for `vw_available_listings`
CREATE OR REPLACE VIEW `vw_available_listings` AS 
SELECT l.listing_id, l.seller_id, u.full_name AS seller_name, c.category_name, i.item_name, 
       l.image_path, l.weight_kg, l.condition_grade, l.ai_confidence, l.estimated_price, 
       l.city, l.state, l.listing_status, l.created_at 
FROM listings l
JOIN users u ON l.seller_id = u.user_id
JOIN item_types i ON l.item_type_id = i.item_type_id
JOIN categories c ON i.category_id = c.category_id
WHERE l.listing_status = 'available';

-- View structure for `vw_bid_details`
CREATE OR REPLACE VIEW `vw_bid_details` AS 
SELECT b.bid_id, b.listing_id, i.item_name, seller.full_name AS seller_name, buyer.full_name AS buyer_name, 
       b.bid_amount, b.bid_status, b.created_at 
FROM bids b
JOIN listings l ON b.listing_id = l.listing_id
JOIN item_types i ON l.item_type_id = i.item_type_id
JOIN users seller ON l.seller_id = seller.user_id
JOIN users buyer ON b.buyer_id = buyer.user_id;

-- View structure for `vw_transaction_details`
CREATE OR REPLACE VIEW `vw_transaction_details` AS 
SELECT t.transaction_id, t.listing_id, i.item_name, seller.full_name AS seller_name, buyer.full_name AS buyer_name, 
       t.final_amount, t.transaction_status, t.payment_status, t.transaction_date, t.completed_at 
FROM transactions t
JOIN listings l ON t.listing_id = l.listing_id
JOIN item_types i ON l.item_type_id = i.item_type_id
JOIN users seller ON t.seller_id = seller.user_id
JOIN users buyer ON t.buyer_id = buyer.user_id;
