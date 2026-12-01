// Tag filter of the examples page: show the cards that carry an active tag of every row.
document.addEventListener("DOMContentLoaded", () => {
  const rows = [...document.querySelectorAll("#tag-filter div")];
  const update = () => {
    const groups = rows
      .map((row) => [...row.querySelectorAll(".tag.active")].map((b) => b.textContent))
      .filter((group) => group.length);
    for (const grid of document.querySelectorAll(".grid.cards")) {
      for (const card of grid.querySelectorAll("li")) {
        const tags = [...card.querySelectorAll(".tag")].map((t) => t.textContent);
        card.hidden = !groups.every((group) => group.some((a) => tags.includes(a)));
      }
      // Hide the grid and its heading if no card is left.
      grid.hidden = !grid.querySelector("li:not([hidden])");
      grid.previousElementSibling.hidden = grid.hidden;
    }
  };
  for (const button of document.querySelectorAll("#tag-filter .tag")) {
    button.onclick = () => {
      button.ariaPressed = button.classList.toggle("active");
      update();
    };
  }
});
