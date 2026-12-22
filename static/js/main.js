const form = document.getElementById("form");
const result = document.getElementById("result");

async function loadHistory() {
  const rows = await (await fetch("/history")).json();
  document.getElementById("history").innerHTML = rows
    .map(r => `<tr><td>${r[0]}</td><td class="${r[1]}">${r[1]}</td><td>${r[2]}%</td></tr>`)
    .join("");
}

form.addEventListener("submit", async e => {
  e.preventDefault();
  const res = await fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(Object.fromEntries(new FormData(form)))
  });
  const data = await res.json();
  if (!res.ok) { result.textContent = data.error; return; }
  const list = Object.entries(data.models).map(([n, s]) => `<li>${n}: ${s}%</li>`).join("");
  result.innerHTML = `<h2 class="${data.level}">${data.level} risk (${data.score}%)</h2><ul>${list}</ul>`;
  loadHistory();
});

loadHistory();
