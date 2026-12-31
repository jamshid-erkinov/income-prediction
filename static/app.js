const form = $("#form");
const CHOICES = {
  education: [5, 7, 9, 10, 12, 13, 14, 15, 16],
  job: ["Exec-managerial", "Prof-specialty", "Tech-support", "Sales", "Adm-clerical", "Craft-repair", "Protective-serv", "Transport-moving",
    "Machine-op-inspct", "Farming-fishing", "Handlers-cleaners", "Other-service"],
  employer: ["Private", "Government", "Own company", "Self-employed"],
  family: ["Married", "Never married", "Divorced or widowed"],
  gains: [0, 4000, 10000, 20000],
};
const chosen = { education: 13, job: "Exec-managerial", employer: "Private", family: "Married", gains: 0 };
let turn = 0, last;

function draw() {
  for (const [name, values] of Object.entries(CHOICES)) {
    const select = form.elements[name], keep = select.value || chosen[name];
    select.innerHTML = values.map((v, i) => `<option value="${v}">${TEXT[lang].options[name][i]}</option>`).join("");
    select.value = keep;
  }
  update();
}

async function update() {
  const f = form.elements, mine = ++turn;
  if (!f.age.checkValidity() || !f.hours.checkValidity() || !f.age.value || !f.hours.value) {
    $("#verdict").textContent = "?"; $("#chance").textContent = t("bad"); return;
  }
  const answer = await api("api/predict", { age: +f.age.value, hours: +f.hours.value, education: +f.education.value, gains: +f.gains.value,
    job: f.job.value, employer: f.employer.value, family: f.family.value });
  if (mine !== turn) return;
  const yes = answer.chance >= 0.5, stamp = $("#stamp");
  $("#verdict").textContent = t(yes ? "yes" : "no");
  $("#chance").textContent = t("chance", { n: num(Math.min(99, Math.max(1, answer.chance * 100))) });
  stamp.className = yes ? "yes" : "";
  if (last !== yes) { void stamp.offsetWidth; stamp.classList.add("new"); }
  last = yes;
}

form.oninput = update;
form.onsubmit = e => e.preventDefault();
start(draw);
