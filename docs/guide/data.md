# Connect your data

`Atlas.build` and `Atlas.advise` accept any of these as the source:

| Source | Example |
|---|---|
| CSV, TSV, JSON, JSON Lines, Parquet | `Atlas.build("products.parquet")` |
| Compressed text files | `Atlas.build("products.csv.gz")` |
| pandas DataFrame | `Atlas.build(df)` |
| List of dicts | `Atlas.build([{"title": "Red shoes"}, ...])` |
| SQL table or view | `Atlas.build("postgresql://user:pass@host/shop", table="products")` |
| SQL query | `Atlas.build(url, query="SELECT id, title FROM products WHERE active")` |

SQL needs the `sql` extra and your database's driver, such as `psycopg` or `pymysql`. Any database SQLAlchemy supports
should work, but the tests cover SQLite only.

## What the catalogue needs

- **One row per product.** If variants are separate rows, group them first or they will fill the results.
- **At least one text column.** A title is enough; brand, category and attributes help.
- **A unique id.** Without one, row numbers are used, and they change when the data is reordered.

Lists and nested values are flattened to text, and HTML tags are removed.

## Updating

An index is a snapshot. Build it again when the catalogue changes; `save` replaces the old one only once the new one is
complete. For prices and stock, check the live value before you show or sell a product.

To keep a fine-tuned model when you rebuild, pass it along:

```python
new = Atlas.build("products.csv", plan=shop.plan, model=shop.engine.model)
```
