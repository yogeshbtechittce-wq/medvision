fetch("https://yogeshjio5770-medvision.hf.space/api/analysis/upload", {
  method: "POST"
})
  .then(res => {
    console.log("Status:", res.status);
    console.log("Headers:", [...res.headers.entries()]);
    return res.text();
  })
  .then(text => {
    console.log("Body snippet:", text.substring(0, 500));
  })
  .catch(err => console.error("Error:", err));
