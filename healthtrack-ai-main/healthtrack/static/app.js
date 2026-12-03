// Progressive enhancement only: every page works without this file.
(function () {
  function reveal(el) { if (el) el.hidden = false; }

  // ---------- symptom form: chips, filter, counter, examples ----------
  var field = document.getElementById("symptoms");
  if (field) {
    var chips = Array.prototype.slice.call(document.querySelectorAll(".chip"));
    var filter = document.getElementById("chip-filter");
    var empty = document.getElementById("chip-empty");
    var counter = document.getElementById("symptom-counter");
    var clear = document.getElementById("clear-symptoms");
    var max = counter ? Number(counter.dataset.max) : 0;

    var terms = function () {
      return field.value.split(/[,;\n]+/).map(function (t) { return t.trim().toLowerCase(); }).filter(Boolean);
    };

    var sync = function () {
      var current = terms();
      chips.forEach(function (chip) {
        chip.setAttribute("aria-pressed", String(current.indexOf(chip.dataset.symptom) !== -1));
      });
      if (counter) {
        counter.textContent = current.length + " of " + max + " symptoms";
        counter.classList.toggle("over", current.length > max);
      }
      if (clear) clear.hidden = current.length === 0;
    };

    chips.forEach(function (chip) {
      reveal(chip);
      chip.addEventListener("click", function () {
        var current = terms();
        var index = current.indexOf(chip.dataset.symptom);
        if (index === -1) current.push(chip.dataset.symptom); else current.splice(index, 1);
        field.value = current.join(", ");
        sync();
      });
    });

    if (filter) {
      reveal(filter);
      filter.addEventListener("input", function () {
        var q = filter.value.trim().toLowerCase();
        var shown = 0;
        chips.forEach(function (chip) {
          chip.hidden = q !== "" && chip.dataset.symptom.indexOf(q) === -1;
          if (!chip.hidden) shown++;
        });
        if (empty) empty.hidden = shown !== 0;
      });
    }

    if (clear) {
      clear.addEventListener("click", function () { field.value = ""; sync(); field.focus(); });
    }

    var examples = document.getElementById("examples");
    if (examples) {
      reveal(examples);
      examples.addEventListener("click", function (event) {
        var button = event.target.closest("[data-example]");
        if (!button) return;
        field.value = button.dataset.example;
        sync();
        field.focus();
      });
    }

    field.addEventListener("input", sync);
    sync();
  }

  // ---------- results: print ----------
  Array.prototype.forEach.call(document.querySelectorAll("[data-print]"), function (button) {
    reveal(button);
    button.addEventListener("click", function () { window.print(); });
  });

  // ---------- saved list: live text filter (the form also works without JS via ?q=) ----------
  var savedFilter = document.getElementById("saved-filter");
  if (savedFilter) {
    var cards = Array.prototype.slice.call(document.querySelectorAll(".saved-card"));
    var count = document.getElementById("saved-count");
    var none = document.getElementById("saved-none");
    var total = count ? Number(count.dataset.total) : cards.length;
    savedFilter.addEventListener("input", function () {
      var q = savedFilter.value.trim().toLowerCase();
      var shown = 0;
      cards.forEach(function (card) {
        var text = card.querySelector(".symptom-summary").textContent + " " + card.querySelector(".mini-predictions").textContent;
        card.hidden = q !== "" && text.toLowerCase().indexOf(q) === -1;
        if (!card.hidden) shown++;
      });
      if (count) count.textContent = (shown === total ? total : shown + " of " + total) + " saved";
      if (none) none.hidden = shown !== 0;
    });
  }
})();
