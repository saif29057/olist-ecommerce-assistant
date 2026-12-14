"""Human-readable documentation of the Olist schema (used by ``explain_schema``
and injected into the Text-to-SQL prompt)."""

TABLES: dict[str, dict] = {
    "customers": {
        "csv": "olist_customers_dataset.csv",
        "description": "One row per customer *per order*. Use customer_unique_id to count real people.",
        "columns": {
            "customer_id": "Key to orders.customer_id (one per order).",
            "customer_unique_id": "Stable identifier of a person across orders.",
            "customer_zip_code_prefix": "First 5 digits of the zip code.",
            "customer_city": "City (lower case, no accents).",
            "customer_state": "Brazilian state code, e.g. SP, RJ, MG.",
        },
    },
    "orders": {
        "csv": "olist_orders_dataset.csv",
        "description": "One row per order with its status and lifecycle timestamps (2016-09 to 2018-10).",
        "columns": {
            "order_id": "Primary key.",
            "customer_id": "FK -> customers.customer_id.",
            "order_status": "delivered, shipped, canceled, unavailable, invoiced, processing, created, approved.",
            "order_purchase_timestamp": "Purchase datetime (TEXT 'YYYY-MM-DD HH:MM:SS').",
            "order_approved_at": "Payment approval datetime.",
            "order_delivered_carrier_date": "Handover to the carrier.",
            "order_delivered_customer_date": "Actual delivery to the customer.",
            "order_estimated_delivery_date": "Delivery date promised to the customer.",
        },
    },
    "order_items": {
        "csv": "olist_order_items_dataset.csv",
        "description": "One row per item in an order (an order can contain several items).",
        "columns": {
            "order_id": "FK -> orders.order_id.",
            "order_item_id": "Item sequence number within the order (1, 2, ...).",
            "product_id": "FK -> products.product_id.",
            "seller_id": "FK -> sellers.seller_id.",
            "shipping_limit_date": "Deadline for the seller to hand over to the carrier.",
            "price": "Item price in BRL.",
            "freight_value": "Freight cost for this item in BRL.",
        },
    },
    "order_payments": {
        "csv": "olist_order_payments_dataset.csv",
        "description": "Payments of an order; an order may be paid with several methods (payment_sequential).",
        "columns": {
            "order_id": "FK -> orders.order_id.",
            "payment_sequential": "Sequence of the payment within the order.",
            "payment_type": "credit_card, boleto, voucher, debit_card, not_defined.",
            "payment_installments": "Number of installments chosen.",
            "payment_value": "Amount paid in BRL.",
        },
    },
    "order_reviews": {
        "csv": "olist_order_reviews_dataset.csv",
        "description": "Customer satisfaction survey sent after delivery.",
        "columns": {
            "review_id": "Review identifier (not strictly unique).",
            "order_id": "FK -> orders.order_id.",
            "review_score": "Score from 1 to 5.",
            "review_comment_title": "Optional title (Portuguese).",
            "review_comment_message": "Optional comment (Portuguese).",
            "review_creation_date": "Date the survey was sent.",
            "review_answer_timestamp": "Date the customer answered.",
        },
    },
    "products": {
        "csv": "olist_products_dataset.csv",
        "description": "Product catalogue. Category names are in Portuguese; join category_translation for English.",
        "columns": {
            "product_id": "Primary key.",
            "product_category_name": "Category (Portuguese), FK -> category_translation.",
            "product_name_length": "Number of characters in the product name.",
            "product_description_length": "Number of characters in the description.",
            "product_photos_qty": "Number of photos.",
            "product_weight_g": "Weight in grams.",
            "product_length_cm": "Length in cm.",
            "product_height_cm": "Height in cm.",
            "product_width_cm": "Width in cm.",
        },
    },
    "sellers": {
        "csv": "olist_sellers_dataset.csv",
        "description": "Sellers (merchants) fulfilling orders on the marketplace.",
        "columns": {
            "seller_id": "Primary key.",
            "seller_zip_code_prefix": "First 5 digits of the zip code.",
            "seller_city": "City.",
            "seller_state": "State code.",
        },
    },
    "category_translation": {
        "csv": "product_category_name_translation.csv",
        "description": "Portuguese -> English category names.",
        "columns": {
            "product_category_name": "Portuguese name (key).",
            "product_category_name_english": "English name.",
        },
    },
    "geolocation": {
        "csv": "olist_geolocation_dataset.csv",
        "description": "Zip prefix -> lat/lng (several rows per prefix). Rarely needed.",
        "columns": {
            "geolocation_zip_code_prefix": "Zip prefix.",
            "geolocation_lat": "Latitude.",
            "geolocation_lng": "Longitude.",
            "geolocation_city": "City.",
            "geolocation_state": "State code.",
        },
    },
}

RELATIONSHIPS = [
    "orders.customer_id = customers.customer_id",
    "order_items.order_id = orders.order_id",
    "order_items.product_id = products.product_id",
    "order_items.seller_id = sellers.seller_id",
    "order_payments.order_id = orders.order_id",
    "order_reviews.order_id = orders.order_id",
    "products.product_category_name = category_translation.product_category_name",
    "customers.customer_zip_code_prefix = geolocation.geolocation_zip_code_prefix",
]

SQL_TIPS = [
    "Timestamps are TEXT: use strftime('%Y-%m', order_purchase_timestamp) or date(...).",
    "Delivery delay in days: julianday(order_delivered_customer_date) - julianday(order_estimated_delivery_date).",
    "Revenue = SUM(order_items.price) (+ freight_value if asked); paid amount = SUM(order_payments.payment_value).",
    "Count distinct customers with COUNT(DISTINCT customers.customer_unique_id).",
    "Use category_translation for English category names.",
]

# Typos in the original CSV headers we fix on load.
COLUMN_RENAMES = {
    "product_name_lenght": "product_name_length",
    "product_description_lenght": "product_description_length",
}
