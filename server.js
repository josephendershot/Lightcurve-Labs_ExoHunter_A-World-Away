import express from "express";
import fetch from "node-fetch";

const app = express();
const PORT = process.env.PORT || 3000;

app.use(express.static("public"));

app.get("/api/exoplanets", async (req, res) => {
  try {
    const query = encodeURIComponent(
      "select pl_name, ra, dec, sy_dist, hostname, disc_year, pl_orbsmax from pscomppars"
    );
    const url = `https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=${query}&format=json`;
    const r = await fetch(url);
    if (!r.ok) throw new Error("NASA API error");
    const data = await r.json();
    res.json(data);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "No se pudieron obtener datos" });
  }
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(`Servidor corriendo en http://0.0.0.0:${PORT}`);
});
