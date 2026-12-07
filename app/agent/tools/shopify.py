from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import Field

from app.agent.shopify_client import raise_user_errors
from app.agent.tools.base import Tool, ToolContext, ToolInput, always, strict_only

_PRODUCT_FIELDS = """
    id title handle status vendor productType tags totalInventory onlineStoreUrl
    variants(first: 10) { nodes { id title price compareAtPrice sku } }
"""


def _product_gid(value: str) -> str:
    value = value.strip()
    return value if value.startswith("gid://") else f"gid://shopify/Product/{value}"


# ----------------------------------------------------------------------
# Reads
# ----------------------------------------------------------------------


class NoInput(ToolInput):
    pass


def _shop_info(ctx: ToolContext, args: NoInput) -> Dict[str, Any]:
    data = ctx.resources.shopify.graphql(
        "{ shop { name myshopifyDomain currencyCode primaryDomain { url } } }"
    )
    return data.get("shop") or {}


class ListProductsInput(ToolInput):
    query: Optional[str] = Field(
        default=None,
        description="Shopify search syntax, e.g. 'status:draft' or 'title:mug*'. Omit for all products.",
    )
    limit: int = Field(default=25, ge=1, le=100)


def _list_products(ctx: ToolContext, args: ListProductsInput) -> List[Dict[str, Any]]:
    data = ctx.resources.shopify.graphql(
        "query($first: Int!, $query: String) { products(first: $first, query: $query) { nodes {"
        + _PRODUCT_FIELDS
        + "} } }",
        {"first": args.limit, "query": args.query},
    )
    return (data.get("products") or {}).get("nodes") or []


class ListOrdersInput(ToolInput):
    query: Optional[str] = Field(
        default=None,
        description="Shopify search syntax, e.g. 'created_at:>=2026-12-01' or 'financial_status:paid'.",
    )
    limit: int = Field(default=25, ge=1, le=100)


def _list_orders(ctx: ToolContext, args: ListOrdersInput) -> List[Dict[str, Any]]:
    # Deliberately no customer names, emails or addresses: the agent needs
    # sales figures, not personal data.
    data = ctx.resources.shopify.graphql(
        """
        query($first: Int!, $query: String) {
          orders(first: $first, query: $query, sortKey: CREATED_AT, reverse: true) {
            nodes {
              id name createdAt displayFinancialStatus displayFulfillmentStatus
              currentTotalPriceSet { shopMoney { amount currencyCode } }
              lineItems(first: 20) { nodes { title quantity } }
            }
          }
        }
        """,
        {"first": args.limit, "query": args.query},
    )
    return (data.get("orders") or {}).get("nodes") or []


# ----------------------------------------------------------------------
# Writes
# ----------------------------------------------------------------------


def _set_price(ctx: ToolContext, product: Dict[str, Any], price: str | None, compare_at: str | None) -> None:
    if price is None and compare_at is None:
        return
    variants = ((product.get("variants") or {}).get("nodes")) or []
    updates = []
    for variant in variants:
        update: Dict[str, Any] = {"id": variant["id"]}
        if price is not None:
            update["price"] = price
        if compare_at is not None:
            update["compareAtPrice"] = compare_at
        updates.append(update)
    if not updates:
        return
    data = ctx.resources.shopify.graphql(
        """
        mutation($productId: ID!, $variants: [ProductVariantsBulkInput!]!) {
          productVariantsBulkUpdate(productId: $productId, variants: $variants) {
            productVariants { id price compareAtPrice }
            userErrors { field message }
          }
        }
        """,
        {"productId": product["id"], "variants": updates},
    )
    raise_user_errors(data.get("productVariantsBulkUpdate"), "set the price")


def _fetch_product(ctx: ToolContext, product_id: str) -> Dict[str, Any]:
    data = ctx.resources.shopify.graphql(
        "query($id: ID!) { product(id: $id) {" + _PRODUCT_FIELDS + "} }",
        {"id": _product_gid(product_id)},
    )
    return data.get("product") or {}


class CreateProductInput(ToolInput):
    title: str = Field(min_length=1, max_length=255)
    description_html: str = Field(description="Product description as HTML.")
    price: Optional[str] = Field(
        default=None, pattern=r"^\d+(\.\d{1,2})?$", description="Price in the store currency, e.g. '24.00'."
    )
    compare_at_price: Optional[str] = Field(default=None, pattern=r"^\d+(\.\d{1,2})?$")
    vendor: Optional[str] = None
    product_type: Optional[str] = None
    tags: List[str] = Field(default_factory=list)


def _create_product(ctx: ToolContext, args: CreateProductInput) -> Dict[str, Any]:
    product_input: Dict[str, Any] = {
        "title": args.title,
        "descriptionHtml": args.description_html,
        "status": "DRAFT",
    }
    if args.vendor:
        product_input["vendor"] = args.vendor
    if args.product_type:
        product_input["productType"] = args.product_type
    if args.tags:
        product_input["tags"] = args.tags
    data = ctx.resources.shopify.graphql(
        "mutation($product: ProductCreateInput!) { productCreate(product: $product) { product {"
        + _PRODUCT_FIELDS
        + "} userErrors { field message } } }",
        {"product": product_input},
    )
    result = data.get("productCreate") or {}
    raise_user_errors(result, "create the product")
    product = result.get("product") or {}
    _set_price(ctx, product, args.price, args.compare_at_price)
    return _fetch_product(ctx, product["id"]) if product.get("id") else product


class UpdateProductInput(ToolInput):
    product_id: str = Field(description="Product id or gid://shopify/Product/... value.")
    title: Optional[str] = Field(default=None, min_length=1, max_length=255)
    description_html: Optional[str] = None
    price: Optional[str] = Field(default=None, pattern=r"^\d+(\.\d{1,2})?$")
    compare_at_price: Optional[str] = Field(default=None, pattern=r"^\d+(\.\d{1,2})?$")
    vendor: Optional[str] = None
    product_type: Optional[str] = None
    tags: Optional[List[str]] = Field(default=None, description="Replaces the product's tags.")


def _update_product_gate(ctx: ToolContext, args: UpdateProductInput) -> str | None:
    if ctx.settings.agent_approval_mode == "strict":
        return "strict approval mode: every store change is confirmed"
    status = str(_fetch_product(ctx, args.product_id).get("status") or "")
    if status != "DRAFT":
        return f"this product is {status or 'of unknown status'}, so the change is visible to shoppers"
    return None


def _update_product(ctx: ToolContext, args: UpdateProductInput) -> Dict[str, Any]:
    product_input: Dict[str, Any] = {"id": _product_gid(args.product_id)}
    for key, value in (
        ("title", args.title),
        ("descriptionHtml", args.description_html),
        ("vendor", args.vendor),
        ("productType", args.product_type),
        ("tags", args.tags),
    ):
        if value is not None:
            product_input[key] = value
    if len(product_input) > 1:
        data = ctx.resources.shopify.graphql(
            "mutation($product: ProductUpdateInput!) { productUpdate(product: $product) {"
            " product { id } userErrors { field message } } }",
            {"product": product_input},
        )
        raise_user_errors(data.get("productUpdate"), "update the product")
    product = _fetch_product(ctx, args.product_id)
    if args.price is not None or args.compare_at_price is not None:
        _set_price(ctx, product, args.price, args.compare_at_price)
        product = _fetch_product(ctx, args.product_id)
    return product


class SetProductStatusInput(ToolInput):
    product_id: str
    status: Literal["ACTIVE", "DRAFT", "ARCHIVED"]


def _set_product_status(ctx: ToolContext, args: SetProductStatusInput) -> Dict[str, Any]:
    data = ctx.resources.shopify.graphql(
        "mutation($product: ProductUpdateInput!) { productUpdate(product: $product) {"
        " product { id } userErrors { field message } } }",
        {"product": {"id": _product_gid(args.product_id), "status": args.status}},
    )
    raise_user_errors(data.get("productUpdate"), "change the product status")
    product = _fetch_product(ctx, args.product_id)
    if args.status == "ACTIVE" and not product.get("onlineStoreUrl"):
        product["note"] = (
            "The product is active but has no Online Store URL yet. It may not be published to the "
            "Online Store sales channel, or the store may still be password protected."
        )
    return product


class CreatePageInput(ToolInput):
    title: str = Field(min_length=1, max_length=255)
    body_html: str = Field(description="Page content as HTML.")
    handle: Optional[str] = Field(default=None, description="URL slug. Generated from the title if omitted.")


def _create_page(ctx: ToolContext, args: CreatePageInput) -> Dict[str, Any]:
    page_input: Dict[str, Any] = {"title": args.title, "body": args.body_html, "isPublished": False}
    if args.handle:
        page_input["handle"] = args.handle
    data = ctx.resources.shopify.graphql(
        """
        mutation($page: PageCreateInput!) {
          pageCreate(page: $page) {
            page { id title handle isPublished }
            userErrors { code field message }
          }
        }
        """,
        {"page": page_input},
    )
    result = data.get("pageCreate") or {}
    raise_user_errors(result, "create the page")
    return result.get("page") or {}


SHOPIFY_TOOLS: List[Tool] = [
    Tool(
        name="shopify_shop_info",
        description=(
            "Read the connected Shopify store's name, domains and currency. Call this first in any "
            "store task: it is also how you find out whether a store is connected at all."
        ),
        input_model=NoInput,
        handler=_shop_info,
    ),
    Tool(
        name="shopify_list_products",
        description="List products in the store with status, prices and tags.",
        input_model=ListProductsInput,
        handler=_list_products,
    ),
    Tool(
        name="shopify_list_orders",
        description=(
            "List recent orders with totals and line items (no customer details). Use it to measure "
            "real sales before recording revenue or judging what sells."
        ),
        input_model=ListOrdersInput,
        handler=_list_orders,
    ),
    Tool(
        name="shopify_create_product",
        description=(
            "Create a product as a DRAFT, which shoppers cannot see. Publishing is a separate step "
            "(shopify_set_product_status) that the owner approves."
        ),
        input_model=CreateProductInput,
        handler=_create_product,
        gate=strict_only("strict approval mode: every store change is confirmed"),
        describe=lambda args: f"Create draft Shopify product '{args.title}'",
    ),
    Tool(
        name="shopify_update_product",
        description=(
            "Change a product's title, description, price, vendor, type or tags. Runs unasked on a "
            "draft; on a live product it waits for the owner because shoppers see the change."
        ),
        input_model=UpdateProductInput,
        handler=_update_product,
        gate=_update_product_gate,
        describe=lambda args: f"Update Shopify product {args.product_id}",
    ),
    Tool(
        name="shopify_set_product_status",
        description=(
            "Publish (ACTIVE), unpublish (DRAFT) or archive a product. Always waits for the owner's "
            "approval, because it changes what the public can buy."
        ),
        input_model=SetProductStatusInput,
        handler=_set_product_status,
        gate=always("it changes what shoppers can see and buy"),
        describe=lambda args: f"Set Shopify product {args.product_id} to {args.status}",
    ),
    Tool(
        name="shopify_create_page",
        description=(
            "Create an unpublished store page (about, shipping, returns, FAQ and so on). The owner "
            "publishes it from the Shopify admin after reading it."
        ),
        input_model=CreatePageInput,
        handler=_create_page,
        gate=strict_only("strict approval mode: every store change is confirmed"),
        describe=lambda args: f"Create unpublished Shopify page '{args.title}'",
    ),
]
