"use strict";

attachGame((ticket) => {
  byId("data").href = ticket.data;
});
