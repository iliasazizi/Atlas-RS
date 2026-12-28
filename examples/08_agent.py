"""What an AI agent sees: connect to the MCP server and find a product.

Needs: pip install 'atlas-rs[agent]'
To plug a real agent in, run `atlas mcp indexes/shop` from its MCP configuration.
"""
import asyncio
import logging
from pathlib import Path

from mcp import Client

from atlas_rs import Atlas
from atlas_rs.agent import create_agent_server

logging.disable(logging.INFO)  # the server would log the error shown at the end
shop = Atlas.build(Path(__file__).parent / "data/products.csv", offline=True)
server = create_agent_server(lambda: shop.engine)


async def main():
    async with Client(server) as agent:
        print("Tools:", [t.name for t in (await agent.list_tools()).tools])
        about = (await agent.call_tool("describe_catalog", {})).structured_content
        print("Categories:", about["attribute_filters"]["category"]["values"][:4], "...")

        # "A blue rain jacket under 120 dollars, waterproof". Prices are in cents.
        request = {"query": "blue rain jacket waterproof", "pagination": {"limit": 2},
                   "filters": {"price": {"max": 12000}, "attributes": {"color": ["blue"]}}}
        found = (await agent.call_tool("search_catalog", {"catalog": request})).structured_content
        for p in found["products"]:
            print(p["title"], p["price_range"]["min"], "not confirmed:", p["why"]["missing"])

        # A wrong filter is an error the agent can correct, never silently ignored.
        request["filters"] = {"attributes": {"waterproof": True}}
        print("Error:", (await agent.call_tool("search_catalog", {"catalog": request})).content[0].text)


asyncio.run(main())
